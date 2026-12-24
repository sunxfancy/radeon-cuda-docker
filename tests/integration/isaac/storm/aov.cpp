// SPDX-License-Identifier: MPL-2.0
#include "pxr/external/boost/python.hpp"
#include "pxr/usdImaging/usdImagingGL/engine.h"
#include "pxr/imaging/hd/renderBuffer.h"

PXR_NAMESPACE_USING_DIRECTIVE

extern "C" void configure_offscreen(PyObject* obj, int size)
{
    auto& engine = pxr_boost::python::extract<UsdImagingGLEngine&>(obj)();
    engine.SetEnablePresentation(false);
    engine.SetRenderBufferSize(GfVec2i(size, size));
}

extern "C" PyObject* read_color(PyObject* obj, int size)
{
    auto& engine = pxr_boost::python::extract<UsdImagingGLEngine&>(obj)();
    auto* buffer = engine.GetAovRenderBuffer(TfToken("color"));
    if (!buffer || buffer->GetWidth() != unsigned(size) ||
        buffer->GetHeight() != unsigned(size) ||
        buffer->GetFormat() != HdFormatFloat16Vec4) {
        PyErr_SetString(PyExc_RuntimeError, "Expected a full RGBA16F color AOV");
        return nullptr;
    }
    buffer->Resolve();
    auto* mapped = static_cast<const char*>(buffer->Map());
    if (!mapped) {
        PyErr_SetString(PyExc_RuntimeError, "Could not map the rendered color AOV");
        return nullptr;
    }
    auto* data = PyBytes_FromStringAndSize(mapped, size * size * 8);
    buffer->Unmap();
    return data;
}
