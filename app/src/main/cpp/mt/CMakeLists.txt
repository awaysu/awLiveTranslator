# Native translation (Opus-MT via CTranslate2 + SentencePiece) and MP3 (LAME) static libraries.
#
#   add_subdirectory(mt)
#   target_link_libraries(<your jni lib> PRIVATE awaymt awaymp3)
#
# Targets: awaymt (mt.h), awaymp3 (mp3.h). Everything they need is linked transitively.
# Vendored sources live in ../third_party. Works with CMake 3.22 + NDK toolchain, any ANDROID_STL
# (built and tested with c++_shared).
cmake_minimum_required(VERSION 3.18)
project(awaymt C CXX)

option(AWAYMT_BUILD_TEST "Build the awaymt_test command line tool" OFF)

set(AWAY_TP "${CMAKE_CURRENT_SOURCE_DIR}/../third_party")

# Gradle debug variants configure with CMAKE_BUILD_TYPE=Debug (-O0), which makes the translator
# many times slower. Keep this subtree optimised regardless of the variant.
string(TOUPPER "${CMAKE_BUILD_TYPE}" _away_bt)
if(_away_bt STREQUAL "DEBUG")
  add_compile_options(-O2 -DNDEBUG)
endif()

# ---------------------------------------------------------------- CTranslate2
# Let plain variables set here win over option()/set(CACHE) in the vendored projects, which
# declare old cmake_minimum_required versions. Nothing below leaks into the parent scope.
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0126 NEW)

set(WITH_MKL OFF)
set(WITH_DNNL OFF)
set(WITH_ACCELERATE OFF)
set(WITH_OPENBLAS OFF)
set(WITH_CUDA OFF)
set(WITH_RUY ON)
set(OPENMP_RUNTIME "NONE")
set(BUILD_CLI OFF)
set(BUILD_TESTS OFF)
set(BUILD_SHARED_LIBS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# ruy / cpuinfo
set(RUY_MINIMAL_BUILD ON)
set(RUY_ENABLE_INSTALL OFF)
set(CPUINFO_LIBRARY_TYPE "static")
set(CPUINFO_BUILD_TOOLS OFF)
set(CPUINFO_BUILD_UNIT_TESTS OFF)
set(CPUINFO_BUILD_MOCK_TESTS OFF)
set(CPUINFO_BUILD_BENCHMARKS OFF)
set(CPUINFO_BUILD_PKG_CONFIG OFF)
# spdlog
set(SPDLOG_INSTALL OFF)
set(SPDLOG_BUILD_EXAMPLE OFF)
set(SPDLOG_BUILD_TESTS OFF)

add_subdirectory("${AWAY_TP}/CTranslate2" "${CMAKE_CURRENT_BINARY_DIR}/ctranslate2" EXCLUDE_FROM_ALL)
# CTranslate2 unsets CMAKE_POSITION_INDEPENDENT_CODE before defining its library; it ends up in a shared JNI library
set_target_properties(ctranslate2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(NOT WITH_RUY OR NOT TARGET ruy)
  message(FATAL_ERROR "awaymt: CTranslate2 was configured without Ruy; INT8 would fall back to float32")
endif()
message(STATUS "awaymt: CTranslate2 with Ruy backend, OPENMP_RUNTIME=${OPENMP_RUNTIME}")

# ---------------------------------------------------------------- SentencePiece (runtime only)
# Own target instead of the upstream CMake project: that one always builds the trainer and the
# spm_* executables. Uses the bundled protobuf-lite and absl subset.
set(SPM_DIR "${AWAY_TP}/sentencepiece")
file(STRINGS "${SPM_DIR}/VERSION.txt" AWAY_SPM_VERSION)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/spm_gen/config.h.tmp"
"#ifndef CONFIG_H_
#define CONFIG_H_
#define VERSION \"${AWAY_SPM_VERSION}\"
#define PACKAGE \"sentencepiece\"
#define PACKAGE_STRING \"sentencepiece\"
#define INSTALL_DATADIR \"\"
#endif
")
configure_file("${CMAKE_CURRENT_BINARY_DIR}/spm_gen/config.h.tmp"
               "${CMAKE_CURRENT_BINARY_DIR}/spm_gen/config.h" COPYONLY)

set(SPM_PB "${SPM_DIR}/third_party/protobuf-lite")
add_library(away_sentencepiece STATIC
  ${SPM_PB}/arena.cc
  ${SPM_PB}/arenastring.cc
  ${SPM_PB}/bytestream.cc
  ${SPM_PB}/coded_stream.cc
  ${SPM_PB}/common.cc
  ${SPM_PB}/extension_set.cc
  ${SPM_PB}/generated_enum_util.cc
  ${SPM_PB}/generated_message_table_driven_lite.cc
  ${SPM_PB}/generated_message_util.cc
  ${SPM_PB}/implicit_weak_message.cc
  ${SPM_PB}/int128.cc
  ${SPM_PB}/message_lite.cc
  ${SPM_PB}/parse_context.cc
  ${SPM_PB}/repeated_field.cc
  ${SPM_PB}/status.cc
  ${SPM_PB}/statusor.cc
  ${SPM_PB}/stringpiece.cc
  ${SPM_PB}/stringprintf.cc
  ${SPM_PB}/structurally_valid.cc
  ${SPM_PB}/strutil.cc
  ${SPM_PB}/time.cc
  ${SPM_PB}/wire_format_lite.cc
  ${SPM_PB}/zero_copy_stream.cc
  ${SPM_PB}/zero_copy_stream_impl.cc
  ${SPM_PB}/zero_copy_stream_impl_lite.cc
  ${SPM_DIR}/src/builtin_pb/sentencepiece.pb.cc
  ${SPM_DIR}/src/builtin_pb/sentencepiece_model.pb.cc
  ${SPM_DIR}/src/bpe_model.cc
  ${SPM_DIR}/src/char_model.cc
  ${SPM_DIR}/src/error.cc
  ${SPM_DIR}/src/filesystem.cc
  ${SPM_DIR}/src/model_factory.cc
  ${SPM_DIR}/src/model_interface.cc
  ${SPM_DIR}/src/normalizer.cc
  ${SPM_DIR}/src/sentencepiece_processor.cc
  ${SPM_DIR}/src/unigram_model.cc
  ${SPM_DIR}/src/util.cc
  ${SPM_DIR}/src/word_model.cc
  ${SPM_DIR}/third_party/absl/flags/flag.cc
)
target_include_directories(away_sentencepiece
  PUBLIC ${SPM_DIR}/src
  PRIVATE ${SPM_DIR} ${SPM_DIR}/third_party ${SPM_DIR}/third_party/absl ${SPM_PB}
          ${SPM_DIR}/src/builtin_pb ${CMAKE_CURRENT_BINARY_DIR}/spm_gen)
target_compile_definitions(away_sentencepiece PRIVATE HAVE_PTHREAD=1 _USE_INTERNAL_STRING_VIEW)
target_compile_options(away_sentencepiece PRIVATE -w)
set_target_properties(away_sentencepiece PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
if(ANDROID)
  target_link_libraries(away_sentencepiece PUBLIC log)
endif()

# ---------------------------------------------------------------- awaymt
add_library(awaymt STATIC mt.cpp)
target_include_directories(awaymt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(awaymt PROPERTIES
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_compile_options(awaymt PRIVATE -fexceptions -frtti)
target_link_libraries(awaymt PUBLIC ctranslate2 away_sentencepiece)

# ---------------------------------------------------------------- LAME + awaymp3
set(LAME_DIR "${AWAY_TP}/lame")
add_library(away_lame STATIC
  ${LAME_DIR}/libmp3lame/VbrTag.c
  ${LAME_DIR}/libmp3lame/bitstream.c
  ${LAME_DIR}/libmp3lame/encoder.c
  ${LAME_DIR}/libmp3lame/fft.c
  ${LAME_DIR}/libmp3lame/gain_analysis.c
  ${LAME_DIR}/libmp3lame/id3tag.c
  ${LAME_DIR}/libmp3lame/lame.c
  ${LAME_DIR}/libmp3lame/mpglib_interface.c
  ${LAME_DIR}/libmp3lame/newmdct.c
  ${LAME_DIR}/libmp3lame/presets.c
  ${LAME_DIR}/libmp3lame/psymodel.c
  ${LAME_DIR}/libmp3lame/quantize.c
  ${LAME_DIR}/libmp3lame/quantize_pvt.c
  ${LAME_DIR}/libmp3lame/reservoir.c
  ${LAME_DIR}/libmp3lame/set_get.c
  ${LAME_DIR}/libmp3lame/tables.c
  ${LAME_DIR}/libmp3lame/takehiro.c
  ${LAME_DIR}/libmp3lame/util.c
  ${LAME_DIR}/libmp3lame/vbrquantize.c
  ${LAME_DIR}/libmp3lame/version.c
)
target_include_directories(away_lame
  PUBLIC ${LAME_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/lame_config ${LAME_DIR}/libmp3lame)
target_compile_definitions(away_lame PRIVATE HAVE_CONFIG_H)
target_compile_options(away_lame PRIVATE -w)
set_target_properties(away_lame PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(away_lame PUBLIC m)

add_library(awaymp3 STATIC mp3.c)
target_include_directories(awaymp3 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
set_target_properties(awaymp3 PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_link_libraries(awaymp3 PUBLIC away_lame)

# ---------------------------------------------------------------- CLI test (adb shell)
if(AWAYMT_BUILD_TEST)
  add_executable(awaymt_test test/mt_test.cpp)
  target_link_libraries(awaymt_test PRIVATE awaymt awaymp3)
endif()
