#include "AssetPath.h"
#include <filesystem>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

std::string assetPath(const std::string& name) {
    wchar_t buffer[MAX_PATH];
    DWORD length = GetModuleFileNameW(nullptr, buffer, MAX_PATH);
    if (length == 0 || length == MAX_PATH) return name;  // fall back to the working directory
    std::filesystem::path exeDir = std::filesystem::path(buffer).parent_path();
    return (exeDir / name).string();
}
