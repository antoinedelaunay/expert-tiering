set(TARGET engine)

add_library(${TARGET} STATIC
    engine.cpp
    engine.h
    telemetry.cpp
    telemetry.h
    tier.cpp
    tier.h
)

target_include_directories(${TARGET} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(${TARGET} PRIVATE ${CMAKE_SOURCE_DIR}/ggml/src)
target_link_libraries(${TARGET} PUBLIC llama)
target_compile_features(${TARGET} PUBLIC cxx_std_17)
