// Copyright © 2024 Apple Inc.

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <type_traits>

#include "mlx/backend/common/hadamard.h"
#include "mlx/backend/cpu/copy.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/primitives.h"

namespace mlx::core {

namespace {

constexpr int kMaxHadamardM = 28;
constexpr int kSubtreeTile = 2048;

template <int M>
constexpr std::array<uint32_t, M * M> parse_hadamard_sign_masks(
    std::string_view matrix) {
  std::array<uint32_t, M * M> masks{};
  size_t row = 0;
  size_t col = 0;
  for (char c : matrix) {
    if (c == '+' || c == '-') {
      masks[col * M + row] = (c == '+') ? 0u : 0x80000000u;
      if (++col == M) {
        col = 0;
        ++row;
      }
    }
  }
  return masks;
}

constexpr auto kH12SignMasks = parse_hadamard_sign_masks<12>(h12);
constexpr auto kH20SignMasks = parse_hadamard_sign_masks<20>(h20);
constexpr auto kH28SignMasks = parse_hadamard_sign_masks<28>(h28);

const uint32_t* hadamard_sign_masks(int m) {
  switch (m) {
    case 12:
      return kH12SignMasks.data();
    case 20:
      return kH20SignMasks.data();
    case 28:
      return kH28SignMasks.data();
    default:
      return nullptr;
  }
}

inline float apply_sign(float x, uint32_t mask) {
  return std::bit_cast<float>(std::bit_cast<uint32_t>(x) ^ mask);
}

// Fuses stages h = 1, 2, 4 in registers for each 8-element block.
template <bool ApplyScale>
void hadamard_radix8_pass(float* data, int n, float scale) {
  for (int base = 0; base < n; base += 8) {
    float* p = data + base;
    float x0 = p[0];
    float x1 = p[1];
    float x2 = p[2];
    float x3 = p[3];
    float x4 = p[4];
    float x5 = p[5];
    float x6 = p[6];
    float x7 = p[7];

    float a0 = x0 + x1;
    float a1 = x0 - x1;
    float a2 = x2 + x3;
    float a3 = x2 - x3;
    float a4 = x4 + x5;
    float a5 = x4 - x5;
    float a6 = x6 + x7;
    float a7 = x6 - x7;

    float b0 = a0 + a2;
    float b1 = a1 + a3;
    float b2 = a0 - a2;
    float b3 = a1 - a3;
    float b4 = a4 + a6;
    float b5 = a5 + a7;
    float b6 = a4 - a6;
    float b7 = a5 - a7;

    float c0 = b0 + b4;
    float c1 = b1 + b5;
    float c2 = b2 + b6;
    float c3 = b3 + b7;
    float c4 = b0 - b4;
    float c5 = b1 - b5;
    float c6 = b2 - b6;
    float c7 = b3 - b7;

    if constexpr (ApplyScale) {
      c0 *= scale;
      c1 *= scale;
      c2 *= scale;
      c3 *= scale;
      c4 *= scale;
      c5 *= scale;
      c6 *= scale;
      c7 *= scale;
    }

    p[0] = c0;
    p[1] = c1;
    p[2] = c2;
    p[3] = c3;
    p[4] = c4;
    p[5] = c5;
    p[6] = c6;
    p[7] = c7;
  }
}

// Fuses consecutive butterfly stages h and 2*h for h >= 8.
template <bool ApplyScale>
void hadamard_radix4_stage(float* data, int n, int h, float scale) {
  int step = h << 2;
  for (int base = 0; base < n; base += step) {
    float* p0 = data + base;
    float* p1 = p0 + h;
    float* p2 = p1 + h;
    float* p3 = p2 + h;
    for (int k = 0; k < h; k += 8) {
      float x0[8], x1[8], x2[8], x3[8];
      float b0[8], b1[8], b2[8], b3[8];
      for (int lane = 0; lane < 8; ++lane) {
        x0[lane] = p0[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        x1[lane] = p1[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        x2[lane] = p2[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        x3[lane] = p3[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        float a0 = x0[lane] + x1[lane];
        float a1 = x0[lane] - x1[lane];
        float a2 = x2[lane] + x3[lane];
        float a3 = x2[lane] - x3[lane];

        b0[lane] = a0 + a2;
        b1[lane] = a1 + a3;
        b2[lane] = a0 - a2;
        b3[lane] = a1 - a3;
        if constexpr (ApplyScale) {
          b0[lane] *= scale;
          b1[lane] *= scale;
          b2[lane] *= scale;
          b3[lane] *= scale;
        }
      }
      for (int lane = 0; lane < 8; ++lane) {
        p0[k + lane] = b0[lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        p1[k + lane] = b1[lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        p2[k + lane] = b2[lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        p3[k + lane] = b3[lane];
      }
    }
  }
}

template <bool ApplyScale>
void hadamard_radix2_stage(float* data, int n, int h, float scale) {
  int step = h << 1;
  for (int base = 0; base < n; base += step) {
    float* p0 = data + base;
    float* p1 = p0 + h;
    for (int k = 0; k < h; k += 8) {
      float x0[8], x1[8];
      float y0[8], y1[8];
      for (int lane = 0; lane < 8; ++lane) {
        x0[lane] = p0[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        x1[lane] = p1[k + lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        y0[lane] = x0[lane] + x1[lane];
        y1[lane] = x0[lane] - x1[lane];
        if constexpr (ApplyScale) {
          y0[lane] *= scale;
          y1[lane] *= scale;
        }
      }
      for (int lane = 0; lane < 8; ++lane) {
        p0[k + lane] = y0[lane];
      }
      for (int lane = 0; lane < 8; ++lane) {
        p1[k + lane] = y1[lane];
      }
    }
  }
}

template <bool ApplyScale>
void hadamard_n_pow2(float* acc, int n, int m, float scale) {
  if (n <= 1) {
    return;
  }
  if (n == 2) {
    for (int b = 0; b < m; ++b) {
      float* p = acc + size_t(b) * 2;
      float x = p[0];
      float y = p[1];
      if constexpr (ApplyScale) {
        p[0] = (x + y) * scale;
        p[1] = (x - y) * scale;
      } else {
        p[0] = x + y;
        p[1] = x - y;
      }
    }
    return;
  }
  if (n == 4) {
    for (int b = 0; b < m; ++b) {
      float* p = acc + size_t(b) * 4;
      float a0 = p[0] + p[1];
      float a1 = p[0] - p[1];
      float a2 = p[2] + p[3];
      float a3 = p[2] - p[3];
      if constexpr (ApplyScale) {
        p[0] = (a0 + a2) * scale;
        p[1] = (a1 + a3) * scale;
        p[2] = (a0 - a2) * scale;
        p[3] = (a1 - a3) * scale;
      } else {
        p[0] = a0 + a2;
        p[1] = a1 + a3;
        p[2] = a0 - a2;
        p[3] = a1 - a3;
      }
    }
    return;
  }

  int tile = std::min(n, kSubtreeTile);
  bool tile_is_full = (tile == n);
  for (int b = 0; b < m; ++b) {
    float* data = acc + size_t(b) * n;
    for (int tile_base = 0; tile_base < n; tile_base += tile) {
      float* tp = data + tile_base;
      if (tile == 8) {
        hadamard_radix8_pass<ApplyScale>(tp, 8, scale);
        continue;
      }
      hadamard_radix8_pass<false>(tp, tile, 1.0f);
      int h = 8;
      while (h * 4 < tile) {
        hadamard_radix4_stage<false>(tp, tile, h, 1.0f);
        h <<= 2;
      }
      if (h * 4 == tile) {
        if (tile_is_full) {
          hadamard_radix4_stage<ApplyScale>(tp, tile, h, scale);
        } else {
          hadamard_radix4_stage<false>(tp, tile, h, 1.0f);
        }
      } else if (h < tile) {
        if (tile_is_full) {
          hadamard_radix2_stage<ApplyScale>(tp, tile, h, scale);
        } else {
          hadamard_radix2_stage<false>(tp, tile, h, 1.0f);
        }
      }
    }

    if (!tile_is_full) {
      int h = tile;
      while (h * 4 < n) {
        hadamard_radix4_stage<false>(data, n, h, 1.0f);
        h <<= 2;
      }
      if (h * 4 == n) {
        hadamard_radix4_stage<ApplyScale>(data, n, h, scale);
      } else if (h < n) {
        hadamard_radix2_stage<ApplyScale>(data, n, h, scale);
      }
    }
  }
}

void hadamard_n_generic(float* acc, int n, int m, float scale) {
  for (int b = 0; b < m; b++) {
    auto data_ptr = acc + size_t(b) * n;
    int h = 1;
    int n_over_2 = n / 2;
    while (h < n) {
      for (int i = 0; i < n / 2; i++) {
        int k = i & (h - 1);
        int j = ((i - k) << 1) + k;
        float x = *(data_ptr + j);
        float y = *(data_ptr + j + h);
        *(data_ptr + j) = x + y;
        *(data_ptr + j + h) = x - y;
        if (h == n_over_2) {
          *(data_ptr + j) *= scale;
          *(data_ptr + j + h) *= scale;
        }
      }
      h <<= 1;
    }
  }
}

// Packs B contiguous columns across m blocks to avoid in-place aliasing and
// L1 cache-set conflicts when n is a large power of 2.
template <typename T, int B>
void hadamard_m_tiled(
    const float* acc,
    T* out,
    int n,
    int m,
    float scale,
    const uint32_t* masks) {
  float tile[kMaxHadamardM][B];
  for (int i = 0; i < n; i += B) {
    for (int k = 0; k < m; ++k) {
      const float* src = acc + size_t(k) * n + i;
      for (int lane = 0; lane < B; ++lane) {
        tile[k][lane] = src[lane];
      }
    }
    for (int j = 0; j < m; j += 4) {
      float s0[B] = {};
      float s1[B] = {};
      float s2[B] = {};
      float s3[B] = {};
      for (int k = 0; k < m; ++k) {
        const uint32_t* mk = masks + k * m + j;
        uint32_t m0 = mk[0];
        uint32_t m1 = mk[1];
        uint32_t m2 = mk[2];
        uint32_t m3 = mk[3];
        const float* tk = tile[k];
        for (int lane = 0; lane < B; ++lane) {
          s0[lane] += apply_sign(tk[lane], m0);
        }
        for (int lane = 0; lane < B; ++lane) {
          s1[lane] += apply_sign(tk[lane], m1);
        }
        for (int lane = 0; lane < B; ++lane) {
          s2[lane] += apply_sign(tk[lane], m2);
        }
        for (int lane = 0; lane < B; ++lane) {
          s3[lane] += apply_sign(tk[lane], m3);
        }
      }
      T* dst0 = out + size_t(j) * n + i;
      T* dst1 = dst0 + n;
      T* dst2 = dst1 + n;
      T* dst3 = dst2 + n;
      for (int lane = 0; lane < B; ++lane) {
        dst0[lane] = static_cast<T>(s0[lane] * scale);
      }
      for (int lane = 0; lane < B; ++lane) {
        dst1[lane] = static_cast<T>(s1[lane] * scale);
      }
      for (int lane = 0; lane < B; ++lane) {
        dst2[lane] = static_cast<T>(s2[lane] * scale);
      }
      for (int lane = 0; lane < B; ++lane) {
        dst3[lane] = static_cast<T>(s3[lane] * scale);
      }
    }
  }
}

} // namespace

// n = 2^k component
void hadamard_n(float* acc, int n, int m, float scale) {
  if (n <= 1) {
    return;
  }
  if (!is_power_of_2(n)) {
    hadamard_n_generic(acc, n, m, scale);
    return;
  }
  if (scale == 1.0f) {
    hadamard_n_pow2<false>(acc, n, m, 1.0f);
  } else {
    hadamard_n_pow2<true>(acc, n, m, scale);
  }
}

// m component
template <typename T>
void hadamard_m(
    const float* acc,
    T* out,
    int n,
    int m,
    float scale,
    const uint32_t* masks) {
  assert(m <= kMaxHadamardM && (m % 4) == 0 && masks != nullptr);
  if (n >= 8 && (n & 7) == 0) {
    hadamard_m_tiled<T, 8>(acc, out, n, m, scale, masks);
    return;
  }
  if (n == 4) {
    hadamard_m_tiled<T, 4>(acc, out, 4, m, scale, masks);
    return;
  }
  if (n == 1) {
    float tile[kMaxHadamardM];
    for (int k = 0; k < m; ++k) {
      tile[k] = acc[k];
    }
    for (int j = 0; j < m; j += 4) {
      float s[4] = {};
      for (int k = 0; k < m; ++k) {
        const uint32_t* mk = masks + k * m + j;
        float x = tile[k];
        for (int r = 0; r < 4; ++r) {
          s[r] += apply_sign(x, mk[r]);
        }
      }
      for (int r = 0; r < 4; ++r) {
        out[j + r] = static_cast<T>(s[r] * scale);
      }
    }
    return;
  }

  for (int i = 0; i < n; ++i) {
    float tile[kMaxHadamardM];
    for (int k = 0; k < m; ++k) {
      tile[k] = acc[size_t(k) * n + i];
    }
    for (int j = 0; j < m; j += 4) {
      float s[4] = {};
      for (int k = 0; k < m; ++k) {
        const uint32_t* mk = masks + k * m + j;
        float x = tile[k];
        for (int r = 0; r < 4; ++r) {
          s[r] += apply_sign(x, mk[r]);
        }
      }
      for (int r = 0; r < 4; ++r) {
        out[size_t(j + r) * n + i] = static_cast<T>(s[r] * scale);
      }
    }
  }
}

float* hadamard_accumulator(int length, cpu::CommandEncoder& encoder) {
  array acc({length}, float32, nullptr, {});
  acc.set_data(allocator::malloc(acc.nbytes()));
  encoder.add_temporary(acc);
  encoder.set_input_array(acc);
  return acc.data<float>();
}

template <typename T>
void hadamard_row(
    float* work,
    T* row,
    int n,
    int m,
    float scale,
    const uint32_t* masks) {
  hadamard_n(work, n, m, m > 1 ? 1.0f : scale);
  if (m > 1) {
    hadamard_m(work, row, n, m, scale, masks);
  } else if constexpr (!std::is_same_v<T, float>) {
    std::copy_n(work, n, row);
  }
}

template <typename T>
void hadamard(array& out, int n, int m, float scale, Stream stream) {
  auto& encoder = cpu::get_command_encoder(stream);
  encoder.set_output_array(out);
  auto out_ptr = out.data<T>();
  auto width = out.shape(-1);
  auto size = out.size();
  const uint32_t* masks = hadamard_sign_masks(m);
  if constexpr (std::is_same_v<T, float>) {
    encoder.dispatch([out_ptr, size, width, n, m, scale, masks]() {
      for (size_t offset = 0; offset < size; offset += width) {
        auto row = out_ptr + offset;
        hadamard_row(row, row, n, m, scale, masks);
      }
    });
  } else {
    auto scratch = hadamard_accumulator(width, encoder);
    encoder.dispatch([out_ptr, scratch, size, width, n, m, scale, masks]() {
      for (size_t offset = 0; offset < size; offset += width) {
        auto row = out_ptr + offset;
        std::copy_n(row, width, scratch);
        hadamard_row(scratch, row, n, m, scale, masks);
      }
    });
  }
}

void Hadamard::eval_cpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 1);
  auto& in = inputs[0];

  // Copy input to output
  if (in.flags().row_contiguous && in.is_donatable()) {
    out.copy_shared_buffer(in);
  } else {
    copy_cpu(
        in,
        out,
        in.flags().row_contiguous ? CopyType::Vector : CopyType::General,
        stream());
  }

  int axis = out.ndim() - 1;
  auto [n, m] = decompose_hadamard(out.shape(axis));

  switch (in.dtype()) {
    case float32:
      return hadamard<float>(out, n, m, scale_, stream());
    case float16:
      return hadamard<float16_t>(out, n, m, scale_, stream());
    case bfloat16:
      return hadamard<bfloat16_t>(out, n, m, scale_, stream());
    default:
      throw std::invalid_argument("[hadamard] Unsupported type.");
  }
}

} // namespace mlx::core
