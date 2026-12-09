# Embeds source files as C++ string literals, one per file (compilers need only support literals of
# 64 KiB), for an array initializer: concatenated in order they compile at run time as one
# translation unit. `#pragma once` and local `#include "..."` lines are dropped.
#
#   cmake -DOUTPUT=<file> -DINPUTS=<a|b|...> -P EmbedSources.cmake
string(REPLACE "|" ";" INPUTS "${INPUTS}")
set(text "")
foreach(input IN LISTS INPUTS)
    file(READ "${input}" body)
    string(REGEX REPLACE "#pragma once[^\n]*\n" "" body "${body}")
    string(REGEX REPLACE "#include \"[^\n]*\n" "" body "${body}")
    string(APPEND text "R\"PFSRC(\n// ---- ${input}\n${body})PFSRC\",\n")
endforeach()
file(WRITE "${OUTPUT}.tmp" "${text}")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
