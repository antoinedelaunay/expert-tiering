# dependencies

find_package(Threads REQUIRED)

# flags

llama_add_compile_flags()

# tools

add_subdirectory(chat)
add_subdirectory(server)
add_subdirectory(gguf-split)
add_subdirectory(imatrix)
add_subdirectory(llama-bench)
add_subdirectory(quantize)
add_subdirectory(tokenize)
