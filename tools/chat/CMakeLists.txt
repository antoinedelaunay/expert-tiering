set(TARGET llama-chat)

add_executable(${TARGET} main.cpp)
target_link_libraries(${TARGET} PRIVATE engine ${CMAKE_THREAD_LIBS_INIT})
target_compile_features(${TARGET} PRIVATE cxx_std_17)
