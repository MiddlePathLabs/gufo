# ONNX Runtime stays in the Gufo process; no Python or HTTP sidecar.
find_path(GUFO_ORT_INCLUDE onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(GUFO_ORT_LIBRARY onnxruntime REQUIRED)
gufo_extension_target(
  NAME gufo_hs_rerank
  SOURCES provider.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_rust gufo_platform "${GUFO_ORT_LIBRARY}"
)
if(TARGET gufo_hs_rerank)
  target_include_directories(gufo_hs_rerank PRIVATE ${GUFO_ORT_INCLUDE} ${PROJECT_SOURCE_DIR})
endif()
