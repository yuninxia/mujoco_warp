# Copyright 2025 The Newton Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Active-world array helpers.

MuJoCo-Warp normally allocates ``Data`` arrays with shape ``(nworld, ...)`` and
therefore full-array ``zero_()`` / ``wp.copy()`` are equivalent to active-world
operations. Elastic simulator memory keeps a high-capacity array while lowering
``Data.nworld`` to a floor. In that mode suffix worlds may be unmapped, so broad
array operations must be limited to the active prefix.
"""

import warp as wp

from mujoco_warp._src.types import vec10

wp.set_module_options({"enable_backward": False})


@wp.kernel
def _zero_float_1d(a: wp.array[float]):
  i = wp.tid()
  a[i] = 0.0


@wp.kernel
def _zero_float_2d(a: wp.array2d[float]):
  i, j = wp.tid()
  a[i, j] = 0.0


@wp.kernel
def _zero_float_3d(a: wp.array3d[float]):
  i, j, k = wp.tid()
  a[i, j, k] = 0.0


@wp.kernel
def _zero_int_1d(a: wp.array[int]):
  i = wp.tid()
  a[i] = 0


@wp.kernel
def _zero_int_2d(a: wp.array2d[int]):
  i, j = wp.tid()
  a[i, j] = 0


@wp.kernel
def _fill_int_1d(value: int, a: wp.array[int]):
  i = wp.tid()
  a[i] = value


@wp.kernel
def _fill_int_2d(value: int, a: wp.array2d[int]):
  i, j = wp.tid()
  a[i, j] = value


@wp.kernel
def _zero_vec2_1d(a: wp.array[wp.vec2]):
  i = wp.tid()
  a[i] = wp.vec2()


@wp.kernel
def _zero_vec2i_2d(a: wp.array2d[wp.vec2i]):
  i, j = wp.tid()
  a[i, j] = wp.vec2i()


@wp.kernel
def _zero_spatial_vector_2d(a: wp.array2d[wp.spatial_vector]):
  i, j = wp.tid()
  a[i, j] = wp.spatial_vector()


@wp.kernel
def _copy_float_2d(src: wp.array2d[float], dst: wp.array2d[float]):
  i, j = wp.tid()
  dst[i, j] = src[i, j]


@wp.kernel
def _copy_float_3d(src: wp.array3d[float], dst: wp.array3d[float]):
  i, j, k = wp.tid()
  dst[i, j, k] = src[i, j, k]


@wp.kernel
def _copy_vec10_2d(src: wp.array2d[vec10], dst: wp.array2d[vec10]):
  i, j = wp.tid()
  dst[i, j] = src[i, j]


def _active_dim(array: wp.array, nworld: int) -> tuple[int, ...]:
  n = int(nworld)
  if n < 0:
    raise ValueError(f"nworld must be non-negative, got {nworld}")
  if n > array.shape[0]:
    raise ValueError(f"nworld {n} exceeds array shape {array.shape}")
  return (n, *array.shape[1:])


def _is_float_dtype(dtype) -> bool:
  return dtype == float or dtype == wp.float32


def _is_int_dtype(dtype) -> bool:
  return dtype == int or dtype == wp.int32


def zero_prefix(array: wp.array, nworld: int):
  """Zero only the first ``nworld`` rows of a world-major array."""
  dim = _active_dim(array, nworld)
  if dim[0] == 0:
    return

  ndim = len(array.shape)
  dtype = array.dtype
  if _is_float_dtype(dtype):
    if ndim == 1:
      wp.launch(_zero_float_1d, dim=dim, outputs=[array])
      return
    if ndim == 2:
      wp.launch(_zero_float_2d, dim=dim, outputs=[array])
      return
    if ndim == 3:
      wp.launch(_zero_float_3d, dim=dim, outputs=[array])
      return
  if _is_int_dtype(dtype):
    if ndim == 1:
      wp.launch(_zero_int_1d, dim=dim, outputs=[array])
      return
    if ndim == 2:
      wp.launch(_zero_int_2d, dim=dim, outputs=[array])
      return
  if dtype == wp.vec2 and ndim == 1:
    wp.launch(_zero_vec2_1d, dim=dim, outputs=[array])
    return
  if dtype == wp.vec2i and ndim == 2:
    wp.launch(_zero_vec2i_2d, dim=dim, outputs=[array])
    return
  if dtype == wp.spatial_vector and ndim == 2:
    wp.launch(_zero_spatial_vector_2d, dim=dim, outputs=[array])
    return

  raise NotImplementedError(f"active zero unsupported for dtype={dtype}, shape={array.shape}")


def fill_prefix(array: wp.array, nworld: int, value: int):
  """Fill only the first ``nworld`` rows of a world-major integer array."""
  dim = _active_dim(array, nworld)
  if dim[0] == 0:
    return

  ndim = len(array.shape)
  dtype = array.dtype
  if _is_int_dtype(dtype):
    if ndim == 1:
      wp.launch(_fill_int_1d, dim=dim, inputs=[value], outputs=[array])
      return
    if ndim == 2:
      wp.launch(_fill_int_2d, dim=dim, inputs=[value], outputs=[array])
      return

  raise NotImplementedError(f"active fill unsupported for dtype={dtype}, shape={array.shape}")


def copy_prefix(dst: wp.array, src: wp.array, nworld: int):
  """Copy only the first ``nworld`` rows of matching world-major arrays."""
  dim = _active_dim(dst, nworld)
  if dim[0] == 0:
    return
  if len(dst.shape) != len(src.shape) or dst.shape[1:] != src.shape[1:]:
    raise ValueError(f"shape mismatch for active copy: dst={dst.shape}, src={src.shape}")
  if dst.dtype != src.dtype:
    raise ValueError(f"dtype mismatch for active copy: dst={dst.dtype}, src={src.dtype}")

  ndim = len(dst.shape)
  dtype = dst.dtype
  if _is_float_dtype(dtype):
    if ndim == 2:
      wp.launch(_copy_float_2d, dim=dim, inputs=[src], outputs=[dst])
      return
    if ndim == 3:
      wp.launch(_copy_float_3d, dim=dim, inputs=[src], outputs=[dst])
      return
  if dtype == vec10 and ndim == 2:
    wp.launch(_copy_vec10_2d, dim=dim, inputs=[src], outputs=[dst])
    return

  raise NotImplementedError(f"active copy unsupported for dtype={dtype}, shape={dst.shape}")
