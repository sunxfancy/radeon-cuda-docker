#!/usr/bin/env bash
# SPDX-License-Identifier: MPL-2.0
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -qy --no-install-recommends g++ libx11-dev libxrandr-dev libshaderc-dev libvulkan-dev libtbb-dev libdisplay-info1
mkdir -p /tmp/hgi-src /tmp/vkh /tmp/hgib/vma /tmp/dozen
tar xf /inputs/openusd.tgz -C /tmp/hgi-src --strip-components=1
tar xf /inputs/vkheaders.tgz -C /tmp/vkh --strip-components=1
dpkg-deb -x /inputs/mesa.deb /tmp/dozen
cp /inputs/vk_enum_string_helper.h /tmp/vkh/include/vulkan/
cp /inputs/vk_mem_alloc.h /tmp/hgib/vma/

cd /tmp/hgi-src
# Match the namespace and Python ABI of Isaac Sim's 0.25.11.kit.2 build.
sed -e 's/@PXR_MAJOR_VERSION@/0/g' -e 's/@PXR_MINOR_VERSION@/25/g' \
    -e 's/@PXR_PATCH_VERSION@/11/g' -e 's/@PXR_VERSION@/2511/g' \
    -e 's/@PXR_USE_NAMESPACES@/1/g' -e 's/@PXR_EXTERNAL_NAMESPACE@/pxr/g' \
    -e 's/@PXR_INTERNAL_NAMESPACE@/pxrInternal_v0_25_11/g' \
    -e 's/@PXR_PYTHON_SUPPORT_ENABLED@/1/g' -e 's/@PXR_PREFER_SAFETY_OVER_SPEED@/0/g' \
    pxr/pxr.h.in > pxr/pxr.h
sed 's|@PXR_WORK_IMPL_HEADER@|"pxr/base/work/workTBB/impl.h"|' \
    pxr/base/work/impl.h.in > pxr/base/work/impl.h
# A surface extension can be advertised even when XOpenDisplay returns null.
# The manual workload renders only into an offscreen color attachment.
sed -i '/createInfo.ppEnabledLayerNames/i\    if (!getenv("DISPLAY")) _hasPresentation = false;' \
    pxr/imaging/hgiVulkan/instance.cpp

cd /tmp/hgib
usd=(/isaac-sim/extscache/omni.usd.libs-*)
flags=(-std=c++17 -O1 -fPIC -DNDEBUG -DPXR_VULKAN_SUPPORT_ENABLED
       -I/tmp/vkh/include -I/tmp/hgi-src -I/tmp/hgib -I/isaac-sim/kit/python/include/python3.12)
for src in /tmp/hgi-src/pxr/imaging/hgiVulkan/*.cpp; do
    g++ "${flags[@]}" -c "$src" -o "$(basename "$src" .cpp).o"
done
g++ -shared -o libusd_hgiVulkan.so ./*.o -L"$usd/bin" -lusd_hgi -lusd_tf -lusd_arch -lusd_trace -lvulkan -lshaderc -lX11
g++ "${flags[@]}" -shared /manual/select.cpp -L. -lusd_hgiVulkan -L"$usd/bin" -lusd_hgi -lvulkan -o select.so
g++ "${flags[@]}" -shared /manual/aov.cpp -L"$usd/bin" -lusd_usdImagingGL -lusd_hd -lusd_python -lusd_tf -o aov.so

cd /isaac-sim
source ./setup_python_env.sh
export PYTHONPATH="$usd:$PYTHONPATH" PXR_PLUGINPATH_NAME="$usd/bin/usd"
export LD_LIBRARY_PATH="/tmp/hgib:$usd/bin:/usr/lib/wsl/lib:/tmp/dozen/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH"
export VK_DRIVER_FILES=/tmp/dozen/usr/share/vulkan/icd.d/dzn_icd.json
unset DISPLAY
exec env LD_PRELOAD=/tmp/hgib/select.so ./kit/python/bin/python3 /manual/camera.py
