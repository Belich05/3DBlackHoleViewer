#pragma once
#include <string>

// Full path to a file next to the executable, so the program works from any working directory
std::string assetPath(const std::string& name);
