idf_component_register(
    SRCS "main.cpp"
    INCLUDE_DIRS "."
    REQUIRES esp-tflite-micro
    PRIV_REQUIRES esp_partition esp_timer
)
