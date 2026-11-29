// features.h -- Team 12 (Parallax), Module 2. The board's feature pipeline, made fast (Mission 3).
//
//   frame -> Hann (symmetric, like numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
//
// Three ways to do the Fourier transform, chosen with FEAT_MODE so we can time each one:
//   0 = the starter's DFT: calls cosf() and sinf() for every (bin, sample) pair
//       -> 257 bins x 480 samples = 123,360 cosf + 123,360 sinf per frame. Correct, very slow.
//   1 = the same DFT, but cos/sin come from a twiddle table built once in begin().
//       cos(2*pi*k*n/N) only has N different values, so we store them and look them up.
//       Still 123,360 multiply-adds per frame, but no trig at all.
//   2 = radix-2 FFT (iterative Cooley-Tukey) using the same table:
//       bit-reverse the input, then log2(N) = 9 stages of N/2 = 256 butterflies = 2,304 butterflies.
// The mel step also only visits the bins where each triangle is non-zero (most weights are 0).
//
// Pure C++, no Arduino calls, so it also compiles on a laptop for testing.
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef FEAT_MODE
#define FEAT_MODE 2
#endif

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    window = alloc(c.win); re = alloc(c.nfft); im = alloc(c.nfft); pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb); melv = alloc(c.mels);
    tcos = alloc(c.nfft); tsin = alloc(c.nfft);
    rev = (uint16_t *)malloc(sizeof(uint16_t) * c.nfft);
    bandLo = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    bandHi = (uint16_t *)malloc(sizeof(uint16_t) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !re || !im || !pw || !melw || !melv || !tcos || !tsin || !rev || !bandLo || !bandHi ||
        (c.mfcc && !dct)) { end(); return false; }

    // Hann window, symmetric (same as numpy.hanning)
    for (int n = 0; n < c.win; n++) window[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (c.win - 1));

    // Twiddle table: tcos[j] = cos(2*pi*j/N), tsin[j] = sin(2*pi*j/N). Built in double, stored as float.
    for (int j = 0; j < c.nfft; j++) {
      tcos[j] = (float)cos(2.0 * M_PI * j / c.nfft);
      tsin[j] = (float)sin(2.0 * M_PI * j / c.nfft);
    }
    // Bit-reversal table: where each input sample goes before the FFT stages.
    int bits = 0; while ((1 << bits) < c.nfft) bits++;
    for (int i = 0; i < c.nfft; i++) {
      int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = (uint16_t)r;
    }

    // HTK mel filterbank (unchanged from the starter, so the numbers stay identical)
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    if (!edge) { end(); return false; }
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    for (int m = 0; m < c.mels; m++) {
      int lo = -1, hi = -1;
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft, a = edge[m], ce = edge[m + 1], b = edge[m + 2], w = 0;
        if (f > a && f <= ce) w = (f - a) / (ce - a);
        else if (f > ce && f < b) w = (b - f) / (b - ce);
        melw[(size_t)m * nb + k] = (float)w;
        if (w > 0) { if (lo < 0) lo = k; hi = k; }
      }
      // only bins lo..hi carry weight; an empty band keeps lo = hi = 0 and sums nothing
      bandLo[m] = (uint16_t)(lo < 0 ? 0 : lo);
      bandHi[m] = (uint16_t)(lo < 0 ? 0 : hi + 1);
    }
    free(edge);
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    for (int n = 0; n < c.win; n++) { re[n] = frame[n] * window[n]; im[n] = 0; }
    for (int n = c.win; n < c.nfft; n++) { re[n] = 0; im[n] = 0; }
#if FEAT_MODE == 0
    dftSlow();
#elif FEAT_MODE == 1
    dftTable();
#else
    fft();
#endif
    const float invN = 1.0f / c.nfft;
    for (int k = 0; k < nb; k++) pw[k] = (re[k] * re[k] + im[k] * im[k]) * invN;
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb; float s = 0;
      for (int k = bandLo[m]; k < bandHi[m]; k++) s += w[k] * pw[k];
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &re, &im, &pw, &melw, &melv, &dct, &tcos, &tsin};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(rev); rev = nullptr; free(bandLo); bandLo = nullptr; free(bandHi); bandHi = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0;
  float *window = nullptr, *re = nullptr, *im = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *tcos = nullptr, *tsin = nullptr;
  uint16_t *rev = nullptr, *bandLo = nullptr, *bandHi = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }

  // MODE 0 -- the starter's DFT, straight from the formula (kept so we can time it):
  //   X[k] = sum over n of x[n] * (cos(2*pi*k*n/N) - j*sin(2*pi*k*n/N))
  void dftSlow() {
    static float xr[2048];
    memcpy(xr, re, sizeof(float) * c.nfft);
    for (int k = 0; k < nb; k++) {
      float sr = 0, si = 0;
      for (int n = 0; n < c.win; n++) {
        float a = 2.0f * (float)M_PI * k * n / c.nfft;
        sr += xr[n] * cosf(a);
        si -= xr[n] * sinf(a);
      }
      re[k] = sr; im[k] = si;
    }
  }

  // MODE 1 -- same sum, but the angle 2*pi*k*n/N is looked up as table index (k*n) mod N.
  // N is a power of two, so "mod N" is just "& (N-1)", and k*n mod N grows by k each step.
  void dftTable() {
    static float xr[2048];
    memcpy(xr, re, sizeof(float) * c.nfft);
    const int mask = c.nfft - 1;
    for (int k = 0; k < nb; k++) {
      float sr = 0, si = 0; int idx = 0;
      for (int n = 0; n < c.win; n++) {
        sr += xr[n] * tcos[idx];
        si -= xr[n] * tsin[idx];
        idx = (idx + k) & mask;
      }
      re[k] = sr; im[k] = si;
    }
  }

  // MODE 2 -- iterative radix-2 FFT, in place on re[]/im[].
  // Step 1: put the samples in bit-reversed order.
  // Step 2: for block sizes len = 2, 4, ..., N combine pairs (a, b) half a block apart:
  //            t = W * x[b],  x[b] = x[a] - t,  x[a] = x[a] + t,   W = exp(-2*pi*i*j/len)
  //         W comes from the table: exp(-2*pi*i*j/len) = cos(2*pi*j*step/N) - i*sin(2*pi*j*step/N),
  //         with step = N/len.
  void fft() {
    const int N = c.nfft;
    for (int i = 0; i < N; i++) {
      int j = rev[i];
      if (j > i) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= N; len <<= 1) {
      const int half = len >> 1, step = N / len;
      for (int i = 0; i < N; i += len) {
        for (int j = 0; j < half; j++) {
          const float wr = tcos[j * step], wi = -tsin[j * step];
          const int a = i + j, b = a + half;
          const float tr = re[b] * wr - im[b] * wi;
          const float ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr;        im[a] += ti;
        }
      }
    }
  }
};
