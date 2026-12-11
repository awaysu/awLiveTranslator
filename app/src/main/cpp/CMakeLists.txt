cmake_minimum_required(VERSION 3.22.1)
project(awaylt C CXX)

# Opus-MT (CTranslate2 + SentencePiece) and the LAME MP3 encoder
add_subdirectory(mt)

add_library(awaylt SHARED
    jni.c
    link_cxx.cpp
    asr/core.c
    asr/par.c
    asr/cohere.c
    asr/zhconv.c
    asr/kernels_neon.c)
# the ASR engine is all hot loops: always optimise it, also in debug builds
target_compile_options(awaylt PRIVATE -O3 -Wall -Wno-unused-function)
target_link_libraries(awaylt PRIVATE awaymt awaymp3 log m)
target_link_options(awaylt PRIVATE -Wl,-z,max-page-size=16384)
