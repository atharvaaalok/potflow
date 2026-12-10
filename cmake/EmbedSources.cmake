# Embeds source files as C++ string literals for an array initializer, a file in pieces of under
# 60,000 bytes cut at line ends (compilers need only support literals of 64 KiB): concatenated in
# order they compile at run time as one translation unit. `#pragma once` and local
# `#include "..."` lines are dropped.
#
#   cmake -DOUTPUT=<file> -DINPUTS=<a|b|...> -P EmbedSources.cmake
string(REPLACE "|" ";" INPUTS "${INPUTS}")
set(text "")
foreach(input IN LISTS INPUTS)
    file(READ "${input}" body)
    string(REGEX REPLACE "#pragma once[^\n]*\n" "" body "${body}")
    string(REGEX REPLACE "#include \"[^\n]*\n" "" body "${body}")
    set(body "\n// ---- ${input}\n${body}")
    string(LENGTH "${body}" size)
    while(size GREATER 60000)
        string(SUBSTRING "${body}" 0 60000 head)
        string(FIND "${head}" "\n" cut REVERSE)
        math(EXPR cut "${cut} + 1")
        string(SUBSTRING "${body}" 0 ${cut} head)
        string(SUBSTRING "${body}" ${cut} -1 body)
        string(APPEND text "R\"PFSRC(${head})PFSRC\",\n")
        string(LENGTH "${body}" size)
    endwhile()
    string(APPEND text "R\"PFSRC(${body})PFSRC\",\n")
endforeach()
file(WRITE "${OUTPUT}.tmp" "${text}")
file(COPY_FILE "${OUTPUT}.tmp" "${OUTPUT}" ONLY_IF_DIFFERENT)
file(REMOVE "${OUTPUT}.tmp")
