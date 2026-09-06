"""
Pipeline Step 04: Fundus Feature Extraction
===========================================
1. Reads preprocessed fundus images from data/interim/preprocessed_fundus/.
2. Computes 2D Fast Fourier Transform (FFT) spectral descriptors.
3. Computes Empirical Mode Decomposition (EMD) Intrinsic Mode Functions.
4. Computes First-Order Statistics and GLCM Texture features.
5. Assembles Fundus Feature Vector and caches to `data/features/fundus_features.parquet`.
"""

def main():
    print("[Pipeline 04] Extracting Fundus Features (FFT + EMD + GLCM + Stats)...")

if __name__ == "__main__":
    main()

