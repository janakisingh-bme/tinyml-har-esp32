// Generic int8 HAR test harness for the original ESP32.
//
// The application never embeds a model.  At boot it validates the `har_test`
// partition, maps the TFLite model directly from flash, allocates one tensor
// arena, and streams one JSON object per test window.  Deploying a new model
// therefore only means rewriting the data partition.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_system.h"
#include "esp_timer.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/schema/schema_generated.h"

// Stable C symbol; avoids depending on IDF private include directories.
extern "C" int esp_clk_cpu_freq(void);

namespace {

constexpr size_t kArenaBytes = 96 * 1024;
constexpr int kWarmupRuns = 10;
constexpr uint32_t kYieldEveryWindows = 16;
constexpr uint32_t kHeaderVersion = 2;
constexpr size_t kWindowLen = 128;
constexpr size_t kChannels = 6;
constexpr size_t kNClasses = 6;
constexpr size_t kWindowBytes = kWindowLen * kChannels;
constexpr size_t kCrcChunkBytes = 4096;
constexpr size_t kMaxWindows = 8192;

// Host-written 80-byte little-endian header.  Model, windows and labels are
// stored at the offsets below; padding between regions is not covered by the
// CRC.
#pragma pack(push, 1)
struct HarHeader {
  char magic[4];
  uint32_t version;
  uint32_t n_windows;
  uint32_t window_len;
  uint32_t channels;
  uint32_t n_classes;
  uint32_t model_offset;
  uint32_t model_len;
  uint32_t windows_offset;
  uint32_t labels_offset;
  float scale;
  int32_t zero_point;
  uint32_t payload_crc32;
  char model_name[16];
  uint32_t reserved[3];
};
#pragma pack(pop)
static_assert(sizeof(HarHeader) == 80, "HAR6 header must be 80 bytes");

const esp_partition_t* g_partition = nullptr;
HarHeader g_header = {};
char g_model_name[17] = {};
const void* g_model_map = nullptr;
esp_partition_mmap_handle_t g_model_handle = 0;

tflite::MicroMutableOpResolver<22> g_resolver;
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;

void* g_arena_raw = nullptr;
uint8_t* g_arena = nullptr;
uint8_t g_window_stage[kWindowBytes] = {};
uint32_t g_crc_table[256] = {};

[[noreturn]] void fail(const char* where, esp_err_t err = ESP_OK) {
  if (err == ESP_OK) {
    printf("{\"type\":\"error\",\"where\":\"%s\"}\n", where);
  } else {
    printf("{\"type\":\"error\",\"where\":\"%s\",\"esp_err\":\"%s\"}\n",
           where, esp_err_to_name(err));
  }
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(50));
  vTaskDelete(nullptr);
  __builtin_unreachable();
}

void crc32_init_table() {
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int bit = 0; bit < 8; ++bit) {
      c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
    }
    g_crc_table[i] = c;
  }
}

uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
  for (size_t i = 0; i < len; ++i) {
    crc = g_crc_table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc;
}

uint32_t crc32_region(uint32_t crc, size_t offset, size_t len) {
  static uint8_t buffer[kCrcChunkBytes];
  for (size_t done = 0; done < len; done += kCrcChunkBytes) {
    const size_t chunk =
        (len - done < kCrcChunkBytes) ? (len - done) : kCrcChunkBytes;
    const esp_err_t err =
        esp_partition_read(g_partition, offset + done, buffer, chunk);
    if (err != ESP_OK) {
      fail("payload_read_for_crc", err);
    }
    crc = crc32_update(crc, buffer, chunk);
  }
  return crc;
}

void load_and_verify_header() {
  g_partition = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, "har_test");
  if (g_partition == nullptr) {
    fail("har_test_partition_missing");
  }

  esp_err_t err =
      esp_partition_read(g_partition, 0, &g_header, sizeof(g_header));
  if (err != ESP_OK) {
    fail("header_read", err);
  }
  if (memcmp(g_header.magic, "HAR6", 4) != 0) {
    fail("header_magic");
  }
  if (g_header.version != kHeaderVersion) {
    fail("header_version");
  }
  if (g_header.n_windows == 0 || g_header.n_windows > kMaxWindows ||
      g_header.window_len != kWindowLen ||
      g_header.channels != kChannels || g_header.n_classes != kNClasses) {
    fail("header_shape");
  }
  if (g_header.reserved[0] != 0 || g_header.reserved[1] != 0 ||
      g_header.reserved[2] != 0) {
    fail("header_reserved");
  }
  if ((g_header.model_offset & 3u) != 0 ||
      (g_header.windows_offset & 3u) != 0 ||
      (g_header.labels_offset & 3u) != 0) {
    fail("header_alignment");
  }

  const size_t windows_bytes =
      static_cast<size_t>(g_header.n_windows) * kWindowBytes;
  const size_t labels_bytes = static_cast<size_t>(g_header.n_windows);

  if (g_header.model_len < 16 ||
      static_cast<uint64_t>(g_header.model_offset) + g_header.model_len >
          g_partition->size) {
    fail("header_model_bounds");
  }
  if (g_header.windows_offset < g_header.model_offset + g_header.model_len ||
      static_cast<uint64_t>(g_header.windows_offset) + windows_bytes >
          g_partition->size) {
    fail("header_window_bounds");
  }
  if (g_header.labels_offset < g_header.windows_offset + windows_bytes ||
      static_cast<uint64_t>(g_header.labels_offset) + labels_bytes >
          g_partition->size) {
    fail("header_label_bounds");
  }

  memcpy(g_model_name, g_header.model_name, sizeof(g_header.model_name));
  g_model_name[sizeof(g_header.model_name)] = '\0';
  if (g_model_name[0] == '\0') {
    fail("header_model_name");
  }

  uint32_t crc = 0xFFFFFFFFu;
  crc = crc32_region(crc, g_header.model_offset, g_header.model_len);
  crc = crc32_region(crc, g_header.windows_offset, windows_bytes);
  crc = crc32_region(crc, g_header.labels_offset, labels_bytes);
  crc ^= 0xFFFFFFFFu;
  if (crc != g_header.payload_crc32) {
    printf("{\"type\":\"error\",\"where\":\"payload_crc\",\"got\":%u,"
           "\"expected\":%u}\n",
           static_cast<unsigned>(crc),
           static_cast<unsigned>(g_header.payload_crc32));
    fflush(stdout);
    fail("payload_crc_mismatch");
  }
}

bool add_required_ops() {
  return g_resolver.AddAdd() == kTfLiteOk &&
         g_resolver.AddConcatenation() == kTfLiteOk &&
         g_resolver.AddConv2D() == kTfLiteOk &&
         g_resolver.AddDepthwiseConv2D() == kTfLiteOk &&
         g_resolver.AddExpandDims() == kTfLiteOk &&
         g_resolver.AddFill() == kTfLiteOk &&
         g_resolver.AddFullyConnected() == kTfLiteOk &&
         g_resolver.AddLogistic() == kTfLiteOk &&
         g_resolver.AddMaxPool2D() == kTfLiteOk &&
         g_resolver.AddMean() == kTfLiteOk &&
         g_resolver.AddMul() == kTfLiteOk &&
         g_resolver.AddPack() == kTfLiteOk &&
         g_resolver.AddReduceMax() == kTfLiteOk &&
         g_resolver.AddReshape() == kTfLiteOk &&
         g_resolver.AddShape() == kTfLiteOk &&
         g_resolver.AddSoftmax() == kTfLiteOk &&
         g_resolver.AddSplit() == kTfLiteOk &&
         g_resolver.AddStridedSlice() == kTfLiteOk &&
         g_resolver.AddSub() == kTfLiteOk &&
         g_resolver.AddTanh() == kTfLiteOk &&
         g_resolver.AddTranspose() == kTfLiteOk &&
         g_resolver.AddUnpack() == kTfLiteOk;
}

void check_tensor_contract() {
  if (g_interpreter->inputs_size() != 1 ||
      g_interpreter->outputs_size() != 1) {
    fail("unexpected_model_io_count");
  }
  g_input = g_interpreter->input(0);
  g_output = g_interpreter->output(0);
  if (g_input == nullptr || g_output == nullptr) {
    fail("null_model_tensor");
  }

  if (g_input->dims->size != 3 || g_input->dims->data[1] != 128 ||
      g_input->dims->data[2] != 6) {
    printf("{\"type\":\"error\",\"where\":\"model_input_shape\","
           "\"rank\":%d,\"dim1\":%d,\"dim2\":%d}\n",
           g_input->dims->size,
           g_input->dims->size > 1 ? g_input->dims->data[1] : -1,
           g_input->dims->size > 2 ? g_input->dims->data[2] : -1);
    fflush(stdout);
    fail("model_input_shape");
  }
  if (g_output->dims->size != 2 || g_output->dims->data[1] != 6) {
    printf("{\"type\":\"error\",\"where\":\"model_output_shape\","
           "\"rank\":%d,\"dim1\":%d}\n",
           g_output->dims->size,
           g_output->dims->size > 1 ? g_output->dims->data[1] : -1);
    fflush(stdout);
    fail("model_output_shape");
  }
  if (g_input->type != kTfLiteInt8 || g_output->type != kTfLiteInt8) {
    fail("model_not_int8");
  }
  if (g_input->bytes != kWindowBytes) {
    fail("model_input_bytes");
  }
  if (std::fabs(g_input->params.scale - g_header.scale) > 1e-9f ||
      g_input->params.zero_point != g_header.zero_point) {
    printf("{\"type\":\"error\",\"where\":\"input_quant_mismatch\","
           "\"header_scale\":%.9g,\"header_zero_point\":%d,"
           "\"model_scale\":%.9g,\"model_zero_point\":%d}\n",
           static_cast<double>(g_header.scale),
           static_cast<int>(g_header.zero_point),
           static_cast<double>(g_input->params.scale),
           static_cast<int>(g_input->params.zero_point));
    fflush(stdout);
    fail("input_quantization_mismatch");
  }
}

void setup_model() {
  esp_err_t err = esp_partition_mmap(
      g_partition, g_header.model_offset, g_header.model_len,
      ESP_PARTITION_MMAP_DATA, &g_model_map, &g_model_handle);
  if (err != ESP_OK) {
    fail("model_mmap", err);
  }

  const tflite::Model* model =
      tflite::GetModel(const_cast<void*>(g_model_map));
  if (model == nullptr) {
    fail("get_model");
  }
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    printf("{\"type\":\"error\",\"where\":\"model_schema_version\","
           "\"got\":%u,\"expected\":%u}\n",
           static_cast<unsigned>(model->version()),
           static_cast<unsigned>(TFLITE_SCHEMA_VERSION));
    fflush(stdout);
    fail("model_schema_version");
  }
  if (!add_required_ops()) {
    fail("add_ops");
  }

  g_arena_raw =
      heap_caps_malloc(kArenaBytes + 15, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (g_arena_raw == nullptr) {
    fail("arena_alloc");
  }
  const uintptr_t raw = reinterpret_cast<uintptr_t>(g_arena_raw);
  g_arena = reinterpret_cast<uint8_t*>((raw + 15u) & ~uintptr_t(15u));

  static tflite::MicroInterpreter static_interpreter(
      model, g_resolver, g_arena, kArenaBytes);
  g_interpreter = &static_interpreter;

  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    fail("allocate_tensors");
  }
  check_tensor_contract();
}

void log_boot() {
  printf("{\"type\":\"boot\",\"fw\":\"har6_tflm_esp32\","
         "\"model_name\":\"%s\",\"model_bytes\":%u,\"header_version\":%u,"
         "\"n_windows\":%u,\"window_len\":%u,\"channels\":%u,"
         "\"n_classes\":%u,\"model_offset\":%u,\"windows_offset\":%u,"
         "\"labels_offset\":%u,\"arena_requested\":%u,\"arena_used\":%u,"
         "\"cpu_hz\":%u,\"free_heap\":%u,\"min_free_heap\":%u,"
         "\"largest_free_block\":%u,\"header_scale\":%.9g,"
         "\"header_zero_point\":%d,\"input_scale\":%.9g,"
         "\"input_zero_point\":%d,\"output_scale\":%.9g,"
         "\"output_zero_point\":%d}\n",
         g_model_name,
         static_cast<unsigned>(g_header.model_len),
         static_cast<unsigned>(g_header.version),
         static_cast<unsigned>(g_header.n_windows),
         static_cast<unsigned>(g_header.window_len),
         static_cast<unsigned>(g_header.channels),
         static_cast<unsigned>(g_header.n_classes),
         static_cast<unsigned>(g_header.model_offset),
         static_cast<unsigned>(g_header.windows_offset),
         static_cast<unsigned>(g_header.labels_offset),
         static_cast<unsigned>(kArenaBytes),
         static_cast<unsigned>(g_interpreter->arena_used_bytes()),
         static_cast<unsigned>(esp_clk_cpu_freq()),
         static_cast<unsigned>(esp_get_free_heap_size()),
         static_cast<unsigned>(esp_get_minimum_free_heap_size()),
         static_cast<unsigned>(heap_caps_get_largest_free_block(
             MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)),
         static_cast<double>(g_header.scale),
         static_cast<int>(g_header.zero_point),
         static_cast<double>(g_input->params.scale),
         static_cast<int>(g_input->params.zero_point),
         static_cast<double>(g_output->params.scale),
         static_cast<int>(g_output->params.zero_point));
  fflush(stdout);
}

void load_window(uint32_t index) {
  const size_t offset =
      static_cast<size_t>(g_header.windows_offset) +
      static_cast<size_t>(index) * kWindowBytes;
  const esp_err_t err =
      esp_partition_read(g_partition, offset, g_window_stage, kWindowBytes);
  if (err != ESP_OK) {
    fail("window_read", err);
  }
  memcpy(g_input->data.int8, g_window_stage, kWindowBytes);
}

uint8_t read_label(uint32_t index) {
  uint8_t label = 0;
  const esp_err_t err = esp_partition_read(
      g_partition, g_header.labels_offset + index, &label, 1);
  if (err != ESP_OK) {
    fail("label_read", err);
  }
  if (label >= g_header.n_classes) {
    fail("label_out_of_range");
  }
  return label;
}

int predict_class() {
  const int8_t* scores = g_output->data.int8;
  int best = 0;
  for (size_t i = 1; i < kNClasses; ++i) {
    if (scores[i] > scores[best]) {
      best = static_cast<int>(i);
    }
  }
  return best;
}

void run_warmups() {
  const uint32_t count =
      (g_header.n_windows < static_cast<uint32_t>(kWarmupRuns))
          ? g_header.n_windows
          : static_cast<uint32_t>(kWarmupRuns);
  for (uint32_t i = 0; i < count; ++i) {
    load_window(i);
    if (g_interpreter->Invoke() != kTfLiteOk) {
      fail("warmup_invoke");
    }
  }
  printf("{\"type\":\"warmups\",\"count\":%u}\n",
         static_cast<unsigned>(count));
  fflush(stdout);
}

void wait_for_host_attach() {
  // Opening the serial port can reset the board, and the host needs a moment
  // to start logging after esptool exits.  Announce a fixed delay so a capture
  // that attaches late still receives the whole test run.
  constexpr uint32_t kStartDelayMs = 8000;
  printf("{\"type\":\"ready\",\"delay_ms\":%u}\n",
         static_cast<unsigned>(kStartDelayMs));
  fflush(stdout);
  vTaskDelay(pdMS_TO_TICKS(kStartDelayMs));
}

void run_measurements() {
  uint32_t correct = 0;
  uint32_t completed = 0;
  int64_t sum_us = 0;
  int64_t sum_sq_us = 0;
  int64_t min_us = INT64_MAX;
  int64_t max_us = 0;

  for (uint32_t i = 0; i < g_header.n_windows; ++i) {
    const uint8_t label = read_label(i);
    load_window(i);

    // Only Invoke() is in the timed region.
    const int64_t start_us = esp_timer_get_time();
    const TfLiteStatus status = g_interpreter->Invoke();
    const int64_t end_us = esp_timer_get_time();

    if (status != kTfLiteOk) {
      fail("invoke");
    }
    const int64_t elapsed_us = (end_us > start_us) ? (end_us - start_us) : 0;
    const int predicted = predict_class();
    if (predicted == static_cast<int>(label)) {
      ++correct;
    }
    ++completed;
    sum_us += elapsed_us;
    sum_sq_us += elapsed_us * elapsed_us;
    if (elapsed_us < min_us) {
      min_us = elapsed_us;
    }
    if (elapsed_us > max_us) {
      max_us = elapsed_us;
    }

    printf("{\"type\":\"run\",\"i\":%u,\"y\":%u,\"p\":%d,\"t_us\":%lld}\n",
           static_cast<unsigned>(i), static_cast<unsigned>(label), predicted,
           static_cast<long long>(elapsed_us));
    fflush(stdout);

    if ((i % kYieldEveryWindows) == (kYieldEveryWindows - 1)) {
      vTaskDelay(1);
    }
  }

  const double mean_us =
      completed ? static_cast<double>(sum_us) / completed : 0.0;
  double stdev_us = 0.0;
  if (completed > 1) {
    const double n = static_cast<double>(completed);
    const double variance =
        (static_cast<double>(sum_sq_us) - n * mean_us * mean_us) / (n - 1.0);
    stdev_us = variance > 0.0 ? std::sqrt(variance) : 0.0;
  }
  const double accuracy =
      completed ? static_cast<double>(correct) / completed : 0.0;
  printf("{\"type\":\"summary\",\"n\":%u,\"correct\":%u,\"accuracy\":%.9f,"
         "\"mean_us\":%.6f,\"stdev_us\":%.6f,\"min_us\":%lld,"
         "\"max_us\":%lld,\"min_free_heap\":%u,\"arena_used\":%u,"
         "\"cpu_hz\":%u}\n",
         static_cast<unsigned>(completed), static_cast<unsigned>(correct),
         accuracy, mean_us, stdev_us, static_cast<long long>(min_us),
         static_cast<long long>(max_us),
         static_cast<unsigned>(esp_get_minimum_free_heap_size()),
         static_cast<unsigned>(g_interpreter->arena_used_bytes()),
         static_cast<unsigned>(esp_clk_cpu_freq()));
  printf("{\"type\":\"done\"}\n");
  fflush(stdout);
}

}  // namespace

extern "C" void app_main(void) {
  printf("{\"type\":\"stage\",\"name\":\"har6_boot\"}\n");
  fflush(stdout);

  crc32_init_table();
  load_and_verify_header();
  setup_model();
  log_boot();
  wait_for_host_attach();
  run_warmups();
  run_measurements();

  for (;;) {
    vTaskDelay(pdMS_TO_TICKS(10000));
  }
}
