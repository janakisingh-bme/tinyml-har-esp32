# Generic HAR TFLite-Micro test firmware.
#
# One application serves every model.  The model, quantized test windows and
# labels all live in the `har_test` data partition, so deploying a different
# model only requires rewriting that partition.

cmake_minimum_required(VERSION 3.16)

set(IDF_TARGET "esp32")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)

project(har6_tflm_esp32)
