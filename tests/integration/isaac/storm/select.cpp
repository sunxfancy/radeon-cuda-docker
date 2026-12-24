// SPDX-License-Identifier: MPL-2.0
#include "pxr/imaging/hgiVulkan/hgi.h"
#include "pxr/imaging/hgiVulkan/device.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>

PXR_NAMESPACE_OPEN_SCOPE

// This process alone supplies Vulkan as the default factory to Kit's USD build.
HgiUniquePtr Hgi::CreatePlatformDefaultHgi()
{
    auto hgi = std::make_unique<HgiVulkan>();
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(
        hgi->GetPrimaryDevice()->GetVulkanPhysicalDevice(), &props);
    std::fprintf(stderr, "HgiVulkan device: %s\n", props.deviceName);
    if (props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ||
        !std::strstr(props.deviceName, "Radeon") || !hgi->IsBackendSupported()) {
        throw std::runtime_error("Expected a supported discrete Radeon Vulkan device");
    }
    return hgi;
}

PXR_NAMESPACE_CLOSE_SCOPE
