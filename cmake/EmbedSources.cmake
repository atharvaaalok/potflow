# Concatenates source files into one C++ string literal, dropping `#pragma once` and local
# `#include "..."` lines, so that kernels split over several headers compile at run time as one
# translation unit.
#
#   cmake -DOUTPUT=<file> -DINPUTS=<a|b|...> -P EmbedSources.cmake
string(REPLACE "|" ";" INPUTS "${INPUTS}")
set(text "")
foreach(input IN LISTS INPUTS)
    file(READ "${input}" body)
    string(REGEX REPLACE "#pragma once[^\n]*\n" "" body "${body}")
    string(REGEX REPLACE "#include \"[^\n]*\n" "" body "${body}")
    string(APPEND text "// ---- ${input}\n${body}")
endforeach()
file(WRITE "${OUTPUT}.tmp" "R\"PFSRC(\n${text})PFSRC\"\n")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
