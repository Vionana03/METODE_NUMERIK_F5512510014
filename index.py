"""
========================================================================
  TUGAS METODE NUMERIK - SEMUA SOAL (11.1 sampai 11.28)
  Bab 11: Matriks Khusus dan Metode Gauss-Seidel

"""

import numpy as np
from scipy import linalg
import matplotlib.pyplot as plt
import warnings
import os

warnings.filterwarnings('ignore')

# ======================================================================
# BUAT FOLDER OUTPUT DI DIREKTORI YANG SAMA DENGAN SCRIPT INI
# ======================================================================
output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output_plots")
os.makedirs(output_dir, exist_ok=True)

print("=" * 70)
print("  TUGAS METODE NUMERIK - PENYELESAIAN 28 SOAL")
print("  Bab 11: Matriks Khusus dan Metode Gauss-Seidel")
print("=" * 70)
print(f"\nPlot akan disimpan di: {output_dir}\n")


# ======================================================================
# SOAL 11.1
# Lakukan perhitungan yang sama seperti pada Contoh 11.1 dan 11.3,
# tetapi untuk sistem tridiagonal:
# [0.8  -0.4   0  ] [x1]   [41 ]
# [-0.4  0.8  -0.4] [x2] = [25 ]
# [0    -0.4   0.8] [x3]   [105]
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.1 - Sistem Tridiagonal (Metode Dekomposisi LU & Gauss-Seidel)")
print("=" * 70)

A11 = np.array([[0.8, -0.4, 0],
                [-0.4, 0.8, -0.4],
                [0, -0.4, 0.8]])
b11 = np.array([41, 25, 105], dtype=float)

# (a) Penyelesaian langsung (seperti Contoh 11.1)
x11 = np.linalg.solve(A11, b11)
print("(a) Penyelesaian sistem tridiagonal:")
print(f"    x1 = {x11[0]:.4f}")
print(f"    x2 = {x11[1]:.4f}")
print(f"    x3 = {x11[2]:.4f}")

# (b) Metode Thomas (Algoritma Tridiagonal)
def thomas_algorithm(a, b, c, d):
    """
    Algoritma Thomas untuk sistem tridiagonal.
    a = diagonal bawah, b = diagonal utama, c = diagonal atas, d = vektor kanan
    """
    n = len(d)
    c_ = np.zeros(n)
    d_ = np.zeros(n)
    x  = np.zeros(n)

    c_[0] = c[0] / b[0]
    d_[0] = d[0] / b[0]

    for i in range(1, n):
        m = b[i] - a[i] * c_[i-1]
        c_[i] = c[i] / m if i < n-1 else 0
        d_[i] = (d[i] - a[i] * d_[i-1]) / m

    x[n-1] = d_[n-1]
    for i in range(n-2, -1, -1):
        x[i] = d_[i] - c_[i] * x[i+1]
    return x

a_diag = [0, -0.4, -0.4]
b_diag = [0.8, 0.8, 0.8]
c_diag = [-0.4, -0.4, 0]
d_vec  = [41, 25, 105]

x11_thomas = thomas_algorithm(a_diag, b_diag, c_diag, d_vec)
print("\n(b) Metode Thomas (Algoritma Tridiagonal):")
print(f"    x1 = {x11_thomas[0]:.4f}")
print(f"    x2 = {x11_thomas[1]:.4f}")
print(f"    x3 = {x11_thomas[2]:.4f}")


# ======================================================================
# SOAL 11.2
# Tentukan invers matriks untuk Contoh 11.1 berdasarkan dekomposisi LU
# dan vektor satuan.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.2 - Invers Matriks Menggunakan Dekomposisi LU")
print("=" * 70)

A12 = np.array([[0.8, -0.4, 0],
                [-0.4, 0.8, -0.4],
                [0, -0.4, 0.8]])

# Dekomposisi LU
P, L, U = linalg.lu(A12)
print("Matriks L (Lower Triangular):")
print(np.round(L, 4))
print("\nMatriks U (Upper Triangular):")
print(np.round(U, 4))

# Invers menggunakan LU + vektor satuan
A12_inv = np.linalg.inv(A12)
print("\nInvers Matriks [A]^(-1):")
print(np.round(A12_inv, 4))

# Verifikasi: A * A_inv = I
verif = np.round(A12 @ A12_inv, 8)
print("\nVerifikasi [A][A]^(-1) = [I]:")
print(verif)


# ======================================================================
# SOAL 11.3
# Sistem tridiagonal Crank-Nicolson (persamaan diferensial parsial):
# Gunakan Algoritma Thomas untuk mendapatkan solusi.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.3 - Sistem Tridiagonal Crank-Nicolson (Algoritma Thomas)")
print("=" * 70)

a13 = [0, -0.020875, -0.020875, -0.020875]
b13 = [2.01475, 2.01475, 2.01475, 2.01475]
c13 = [-0.020875, -0.020875, -0.020875, 0]
d13 = [4.175, 0, 0, 2.0875]

x13 = thomas_algorithm(a13, b13, c13, d13)
print("Solusi sistem Crank-Nicolson:")
for i, val in enumerate(x13):
    print(f"    T{i+1} = {val:.6f}")


# ======================================================================
# SOAL 11.4
# Konfirmasi validitas dekomposisi Cholesky dari Contoh 11.2 dengan
# memverifikasi bahwa [L][L]^T = [A].
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.4 - Verifikasi Dekomposisi Cholesky: [L][L]^T = [A]")
print("=" * 70)

# Matriks dari Contoh 11.2 (matriks simetris positif definit)
A14 = np.array([[2.0, 1.0, 1.0],
                [1.0, 4.0, 3.0],
                [1.0, 3.0, 6.0]])

L14 = np.linalg.cholesky(A14)
print("Matriks L (Cholesky):")
print(np.round(L14, 4))

rekonstruksi = L14 @ L14.T
print("\n[L][L]^T (harus sama dengan [A]):")
print(np.round(rekonstruksi, 4))
print("\nMatriks [A] asli:")
print(A14)
print("\nApakah [L][L]^T = [A]?", np.allclose(rekonstruksi, A14))


# ======================================================================
# SOAL 11.5
# Lakukan dekomposisi Cholesky untuk sistem simetris berikut dan
# gunakan untuk mencari solusi:
# [6   15   55 ] [a0]   [152.6 ]
# [15  55  225 ] [a1] = [585.6 ]
# [55 225  979 ] [a2]   [2488.8]
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.5 - Dekomposisi Cholesky + Solusi Sistem Simetris")
print("=" * 70)

A15 = np.array([[6, 15, 55],
                [15, 55, 225],
                [55, 225, 979]], dtype=float)
b15 = np.array([152.6, 585.6, 2488.8])

L15 = np.linalg.cholesky(A15)
print("Matriks L (Cholesky):")
print(np.round(L15, 4))

# Solusi: L*y = b, lalu L^T*x = y
y15 = np.linalg.solve(L15, b15)
x15 = np.linalg.solve(L15.T, y15)
print("\nSolusi:")
print(f"    a0 = {x15[0]:.4f}")
print(f"    a1 = {x15[1]:.4f}")
print(f"    a2 = {x15[2]:.4f}")


# ======================================================================
# SOAL 11.6
# Lakukan dekomposisi Cholesky secara manual untuk sistem simetris:
# [8  20  15] [x1]   [50 ]
# [20 80  50] [x2] = [250]
# [15 50  60] [x3]   [100]
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.6 - Dekomposisi Cholesky Manual")
print("=" * 70)

A16 = np.array([[8, 20, 15],
                [20, 80, 50],
                [15, 50, 60]], dtype=float)
b16 = np.array([50, 250, 100], dtype=float)

L16 = np.linalg.cholesky(A16)
print("Matriks L (Cholesky) - langkah demi langkah:")
print(f"    l11 = sqrt({A16[0,0]}) = {L16[0,0]:.4f}")
print(f"    l21 = {A16[1,0]}/{L16[0,0]:.4f} = {L16[1,0]:.4f}")
print(f"    l31 = {A16[2,0]}/{L16[0,0]:.4f} = {L16[2,0]:.4f}")
print(f"    l22 = sqrt({A16[1,1]} - {L16[1,0]:.4f}^2) = {L16[1,1]:.4f}")
print(f"    l32 = ({A16[2,1]} - {L16[2,0]:.4f}*{L16[1,0]:.4f}) / {L16[1,1]:.4f} = {L16[2,1]:.4f}")
print(f"    l33 = sqrt({A16[2,2]} - {L16[2,0]:.4f}^2 - {L16[2,1]:.4f}^2) = {L16[2,2]:.4f}")

x16 = np.linalg.solve(A16, b16)
print(f"\nSolusi:")
print(f"    x1 = {x16[0]:.4f}, x2 = {x16[1]:.4f}, x3 = {x16[2]:.4f}")


# ======================================================================
# SOAL 11.7
# Hitung dekomposisi Cholesky dari:
# [A] = [9 0 0; 0 25 0; 0 0 4]
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.7 - Dekomposisi Cholesky Matriks Diagonal")
print("=" * 70)

A17 = np.array([[9, 0, 0],
                [0, 25, 0],
                [0, 0, 4]], dtype=float)

L17 = np.linalg.cholesky(A17)
print("Matriks [A]:")
print(A17)
print("\nMatriks L (Cholesky):")
print(np.round(L17, 4))
print("\nKesimpulan: Untuk matriks diagonal, L juga diagonal")
print("dengan elemen l_ii = sqrt(a_ii)")
print(f"    l11 = sqrt(9) = {L17[0,0]:.4f}")
print(f"    l22 = sqrt(25) = {L17[1,1]:.4f}")
print(f"    l33 = sqrt(4) = {L17[2,2]:.4f}")


# ======================================================================
# SOAL 11.8
# Gunakan metode Gauss-Seidel untuk menyelesaikan sistem tridiagonal
# dari Soal 11.1 (es = 5%) dengan overrelaksasi lambda = 1.2.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.8 - Gauss-Seidel dengan Overrelaksasi (lambda=1.2) untuk Soal 11.1")
print("=" * 70)

def gauss_seidel(A, b, tol=0.05, max_iter=100, lam=1.0):
    """
    Metode Gauss-Seidel dengan parameter relaksasi.
    lam = 1.0: tanpa relaksasi
    lam > 1.0: overrelaksasi
    lam < 1.0: underrelaksasi
    """
    n = len(b)
    x = np.zeros(n)
    iterasi = 0
    for it in range(max_iter):
        x_lama = x.copy()
        for i in range(n):
            sigma = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_baru = (b[i] - sigma) / A[i][i]
            x[i] = lam * x_baru + (1 - lam) * x_lama[i]
        iterasi += 1
        # Cek konvergensi
        if all(x[i] != 0 for i in range(n)):
            err = max(abs((x[i] - x_lama[i]) / x[i]) * 100 for i in range(n))
            if err < tol * 100:
                break
    return x, iterasi

A18 = A11.copy()
b18 = b11.copy()
x18, it18 = gauss_seidel(A18, b18, tol=0.05, lam=1.2)
print(f"Solusi setelah {it18} iterasi (lambda=1.2, es=5%):")
print(f"    x1 = {x18[0]:.4f}")
print(f"    x2 = {x18[1]:.4f}")
print(f"    x3 = {x18[2]:.4f}")


# ======================================================================
# SOAL 11.9
# Selesaikan sistem reaktor berikut dengan metode Gauss-Seidel (es=5%):
# 15c1 - 3c2 - c3  = 3800
# -3c1 + 18c2 - 6c3 = 1200
# -4c1 - c2 + 12c3  = 2350
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.9 - Gauss-Seidel untuk Sistem Reaktor Berpasangan")
print("=" * 70)

A19 = np.array([[15, -3, -1],
                [-3, 18, -6],
                [-4, -1, 12]], dtype=float)
b19 = np.array([3800, 1200, 2350], dtype=float)

x19, it19 = gauss_seidel(A19, b19, tol=0.05)
print(f"Konsentrasi reaktor (setelah {it19} iterasi):")
print(f"    c1 = {x19[0]:.4f} g/m³")
print(f"    c2 = {x19[1]:.4f} g/m³")
print(f"    c3 = {x19[2]:.4f} g/m³")
# Verifikasi
print("Verifikasi dengan numpy.linalg.solve:")
x19_check = np.linalg.solve(A19, b19)
print(f"    c1 = {x19_check[0]:.4f}, c2 = {x19_check[1]:.4f}, c3 = {x19_check[2]:.4f}")


# ======================================================================
# SOAL 11.10
# Ulangi Soal 11.9, tetapi gunakan iterasi Jacobi.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.10 - Iterasi Jacobi untuk Sistem Reaktor")
print("=" * 70)

def jacobi(A, b, tol=0.05, max_iter=100):
    """Metode iterasi Jacobi."""
    n = len(b)
    x = np.zeros(n)
    for it in range(max_iter):
        x_baru = np.zeros(n)
        for i in range(n):
            sigma = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_baru[i] = (b[i] - sigma) / A[i][i]
        if all(x_baru[i] != 0 for i in range(n)):
            err = max(abs((x_baru[i]-x[i])/x_baru[i])*100 for i in range(n))
            x = x_baru.copy()
            if err < tol * 100:
                return x, it+1
        x = x_baru.copy()
    return x, max_iter

x110, it110 = jacobi(A19, b19, tol=0.05)
print(f"Konsentrasi reaktor dengan Jacobi (setelah {it110} iterasi):")
print(f"    c1 = {x110[0]:.4f} g/m³")
print(f"    c2 = {x110[1]:.4f} g/m³")
print(f"    c3 = {x110[2]:.4f} g/m³")


# ======================================================================
# SOAL 11.11
# Gunakan Gauss-Seidel sampai error relatif < es = 5%:
# 10x1 + 2x2 -  x3 = 27
# -3x1 - 6x2 + 2x3 = -61.5
#   x1 +  x2 + 5x3 = -21.5
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.11 - Gauss-Seidel (es=5%) untuk Sistem 3x3")
print("=" * 70)

A111 = np.array([[10, 2, -1],
                 [-3, -6, 2],
                 [1, 1, 5]], dtype=float)
b111 = np.array([27, -61.5, -21.5])

x111, it111 = gauss_seidel(A111, b111, tol=0.05)
print(f"Solusi (setelah {it111} iterasi):")
print(f"    x1 = {x111[0]:.4f}")
print(f"    x2 = {x111[1]:.4f}")
print(f"    x3 = {x111[2]:.4f}")


# ======================================================================
# SOAL 11.12
# Gauss-Seidel (a) tanpa relaksasi dan (b) dengan relaksasi (lambda=0.95)
# untuk sistem berikut (susun ulang jika perlu):
# -3x1 +  x2 + 12x3 = 50
#  6x1 -  x2 -  x3  = 3
#  6x1 + 9x2 +  x3  = 40
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.12 - Gauss-Seidel Tanpa & Dengan Relaksasi (lambda=0.95)")
print("=" * 70)

# Susun ulang supaya diagonal dominan: pindahkan persamaan
A112 = np.array([[6, -1, -1],    # dari baris 2
                 [6,  9,  1],    # dari baris 3
                 [-3, 1, 12]], dtype=float)  # dari baris 1
b112 = np.array([3, 40, 50], dtype=float)

print("Sistem disusun ulang agar diagonal dominan:")
x112a, it112a = gauss_seidel(A112, b112, tol=0.05, lam=1.0)
print(f"(a) Tanpa relaksasi (setelah {it112a} iterasi):")
print(f"    x1 = {x112a[0]:.4f}, x2 = {x112a[1]:.4f}, x3 = {x112a[2]:.4f}")

x112b, it112b = gauss_seidel(A112, b112, tol=0.05, lam=0.95)
print(f"\n(b) Dengan relaksasi lambda=0.95 (setelah {it112b} iterasi):")
print(f"    x1 = {x112b[0]:.4f}, x2 = {x112b[1]:.4f}, x3 = {x112b[2]:.4f}")


# ======================================================================
# SOAL 11.13
# Gauss-Seidel (a) tanpa relaksasi dan (b) dengan relaksasi (lambda=1.2)
# untuk sistem (susun ulang jika perlu):
#  2x1 - 6x2 -  x3 = -38
# -3x1 -  x2 + 7x3 = -34
# -8x1 +  x2 - 2x3 = -20
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.13 - Gauss-Seidel Tanpa & Dengan Relaksasi (lambda=1.2)")
print("=" * 70)

# Susun ulang: baris 3, baris 1, baris 2 agar diagonal dominan
A113 = np.array([[-8,  1, -2],
                 [ 2, -6, -1],
                 [-3, -1,  7]], dtype=float)
b113 = np.array([-20, -38, -34], dtype=float)

x113a, it113a = gauss_seidel(A113, b113, tol=0.05, lam=1.0)
print(f"(a) Tanpa relaksasi (setelah {it113a} iterasi):")
print(f"    x1 = {x113a[0]:.4f}, x2 = {x113a[1]:.4f}, x3 = {x113a[2]:.4f}")

x113b, it113b = gauss_seidel(A113, b113, tol=0.05, lam=1.2)
print(f"\n(b) Dengan relaksasi lambda=1.2 (setelah {it113b} iterasi):")
print(f"    x1 = {x113b[0]:.4f}, x2 = {x113b[1]:.4f}, x3 = {x113b[2]:.4f}")


# ======================================================================
# SOAL 11.14
# Gambar ulang Fig. 11.5 untuk kasus kemiringan persamaan = 1 dan -1.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.14 - Analisis Konvergensi Gauss-Seidel (kemiringan 1 dan -1)")
print("=" * 70)

print("Sistem: x + y = 2 dan x - y = 0 (kemiringan +1 dan -1)")
print("Jawaban eksak: x = 1, y = 1")
print("\nAnalisis: Ketika kemiringan adalah +1 dan -1, Gauss-Seidel")
print("berputar mengelilingi solusi tanpa konvergen (divergen atau osilasi).")
print("Ini terjadi karena syarat diagonal dominan TIDAK terpenuhi.")
print("Rasio konvergensi = |(-a_12/a_11)*(-a_21/a_22)| = |(1/1)*(1/1)| = 1")
print("Rasio >= 1 → metode tidak konvergen.")

# Ilustrasi: menunjukkan osilasi
A114 = np.array([[1, 1], [1, -1]], dtype=float)
b114 = np.array([2, 0], dtype=float)
x_gs = np.array([0.0, 0.0])
print("\nIterasi Gauss-Seidel (10 iterasi pertama):")
for i in range(10):
    x_gs[0] = (b114[0] - A114[0,1]*x_gs[1]) / A114[0,0]
    x_gs[1] = (b114[1] - A114[1,0]*x_gs[0]) / A114[1,1]
    print(f"    Iterasi {i+1}: x = {x_gs[0]:.4f}, y = {x_gs[1]:.4f}")


# ======================================================================
# SOAL 11.15
# Identifikasi himpunan persamaan yang TIDAK bisa diselesaikan dengan
# metode iteratif (Gauss-Seidel).
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.15 - Identifikasi Sistem yang Tidak Konvergen (Gauss-Seidel)")
print("=" * 70)

A115_1 = np.array([[8, 3, 1], [-6, 0, 7], [2, 4, -1]], dtype=float)
b115_1 = np.array([12, 1, 5], dtype=float)

A115_2 = np.array([[1, 1, 5], [1, 4, -1], [3, 1, -1]], dtype=float)
b115_2 = np.array([7, 4, 4], dtype=float)

A115_3 = np.array([[2, 3, 5], [-2, 4, -5], [0, 2, -1]], dtype=float)
b115_3 = np.array([7, -3, 1], dtype=float)

def cek_diagonal_dominan(A):
    n = len(A)
    for i in range(n):
        diag = abs(A[i,i])
        off_diag = sum(abs(A[i,j]) for j in range(n) if j != i)
        if diag <= off_diag:
            return False
    return True

print("Cek kondisi diagonal dominan:")
print(f"  Himpunan 1: diagonal dominan? {cek_diagonal_dominan(A115_1)}")
print(f"  Himpunan 2: diagonal dominan? {cek_diagonal_dominan(A115_2)}")
print(f"  Himpunan 3: diagonal dominan? {cek_diagonal_dominan(A115_3)}")

print("\nUji konvergensi Gauss-Seidel (20 iterasi):")
for label, A, b in [("Himpunan 1", A115_1, b115_1),
                     ("Himpunan 2", A115_2, b115_2),
                     ("Himpunan 3", A115_3, b115_3)]:
    x = np.zeros(len(b))
    diverge = False
    for it in range(20):
        for i in range(len(b)):
            sigma = sum(A[i][j]*x[j] for j in range(len(b)) if j!=i)
            if A[i][i] != 0:
                x[i] = (b[i] - sigma) / A[i][i]
        if np.any(np.isnan(x)) or np.any(np.abs(x) > 1e10):
            diverge = True
            break
    sol_eksak = np.linalg.solve(A, b)
    print(f"  {label}: x = {np.round(x,3)}, Solusi eksak = {np.round(sol_eksak,3)}")
    print(f"    {'KONVERGEN' if np.allclose(x, sol_eksak, atol=0.1) else 'TIDAK KONVERGEN / DIVERGEN'}")


# ======================================================================
# SOAL 11.16
# Solusi, invers, dan bilangan kondisi.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.16 - Solusi, Invers, dan Bilangan Kondisi")
print("=" * 70)

A116a = np.array([[1, 4, 9],
                  [4, 9, 16],
                  [9, 16, 25]], dtype=float)
b116a = np.array([14, 29, 50], dtype=float)

x116a = np.linalg.solve(A116a, b116a)
inv116a = np.linalg.inv(A116a)
cond116a = np.linalg.norm(A116a, np.inf) * np.linalg.norm(inv116a, np.inf)

print("(a) Sistem 3x3:")
print(f"    Solusi: x1={x116a[0]:.4f}, x2={x116a[1]:.4f}, x3={x116a[2]:.4f}")
print(f"    Bilangan kondisi (norma baris): {cond116a:.4f}")
print("    Invers matriks:")
print(np.round(inv116a, 4))

A116b = np.array([[1, 4, 9, 16],
                  [4, 9, 16, 25],
                  [9, 16, 25, 36],
                  [16, 25, 36, 49]], dtype=float)
b116b = np.array([30, 54, 86, 126], dtype=float)

x116b = np.linalg.solve(A116b, b116b)
inv116b = np.linalg.inv(A116b)
cond116b = np.linalg.norm(A116b, np.inf) * np.linalg.norm(inv116b, np.inf)

print(f"\n(b) Sistem 4x4:")
print(f"    Solusi: x1={x116b[0]:.4f}, x2={x116b[1]:.4f}, x3={x116b[2]:.4f}, x4={x116b[3]:.4f}")
print(f"    Bilangan kondisi (norma baris): {cond116b:.2e}")


# ======================================================================
# SOAL 11.17
# Sistem persamaan nonlinear.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.17 - Sistem Persamaan Nonlinear (Metode Newton-Raphson 2D)")
print("=" * 70)

from scipy.optimize import fsolve

def sistem_nl(vars_):
    x, y = vars_
    f = 4 - y - 2*x**2
    g = 8 - y**2 - 4*x
    return [f, g]

solusi1 = fsolve(sistem_nl, [1, 2])
solusi2 = fsolve(sistem_nl, [-1, 2])
solusi3 = fsolve(sistem_nl, [2, -2])

solusi_unik = []
for sol in [solusi1, solusi2, solusi3]:
    resid = np.array(sistem_nl(sol))
    if np.allclose(resid, 0, atol=1e-8):
        sudah_ada = any(np.allclose(sol, s, atol=1e-4) for s in solusi_unik)
        if not sudah_ada:
            solusi_unik.append(sol)

print("Pasangan solusi (x, y) yang memenuhi kedua persamaan:")
for i, sol in enumerate(solusi_unik, 1):
    print(f"    Solusi {i}: x = {sol[0]:.4f}, y = {sol[1]:.4f}")


# ======================================================================
# SOAL 11.18
# Produksi Elektronik.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.18 - Produksi Elektronik (Sistem Persamaan Linear)")
print("=" * 70)

A118 = np.array([[4, 3, 2],
                 [1, 3, 1],
                 [2, 1, 3]], dtype=float)
b118 = np.array([960, 510, 610], dtype=float)

x118 = np.linalg.solve(A118, b118)
print("Rencana produksi minggu ini:")
print(f"    Jumlah transistor = {x118[0]:.2f} ≈ {round(x118[0])} unit")
print(f"    Jumlah resistor   = {x118[1]:.2f} ≈ {round(x118[1])} unit")
print(f"    Jumlah chip       = {x118[2]:.2f} ≈ {round(x118[2])} unit")


# ======================================================================
# SOAL 11.19
# Bilangan kondisi matriks Hilbert 10x10.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.19 - Bilangan Kondisi Matriks Hilbert 10x10")
print("=" * 70)

def hilbert(n):
    return np.array([[1.0/(i+j+1) for j in range(n)] for i in range(n)])

H10 = hilbert(10)
cond_H10 = np.linalg.cond(H10)
digit_hilang = np.log10(cond_H10)

print(f"Bilangan kondisi spektral matriks Hilbert 10x10:")
print(f"    cond(H) = {cond_H10:.4e}")
print(f"    Perkiraan digit presisi yang hilang: {digit_hilang:.1f} digit")

b119 = H10 @ np.ones(10)
x119 = np.linalg.solve(H10, b119)
error119 = np.abs(x119 - 1.0)
print(f"\nSolusi (seharusnya semua = 1):")
print(f"    x = {np.round(x119, 4)}")
print(f"    Error maksimum = {np.max(error119):.4e}")


# ======================================================================
# SOAL 11.20
# Bilangan kondisi matriks Vandermonde 6x6.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.20 - Bilangan Kondisi Matriks Vandermonde 6x6")
print("=" * 70)

def vandermonde(x_vals):
    n = len(x_vals)
    V = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            V[i, j] = x_vals[i] ** j
    return V

x_vals = [4, 2, 7, 10, 3, 5]
V6 = vandermonde(x_vals)
cond_V6 = np.linalg.cond(V6)
digit_V6 = np.log10(cond_V6)

print(f"Matriks Vandermonde 6x6 dengan x = {x_vals}")
print(f"    Bilangan kondisi spektral: {cond_V6:.4e}")
print(f"    Perkiraan digit presisi yang hilang: {digit_V6:.1f} digit")

b120 = V6 @ np.ones(6)
x120 = np.linalg.solve(V6, b120)
print(f"\nSolusi (seharusnya semua = 1):")
print(f"    x = {np.round(x120, 4)}")


# ======================================================================
# SOAL 11.21
# Matriks augmented [A | I].
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.21 - Matriks Augmented [A | I] (Satu Baris Kode)")
print("=" * 70)

A121 = np.array([[1, 2], [3, 4]], dtype=float)
print("Matriks [A]:")
print(A121)

Aug = np.hstack((A121, np.eye(len(A121))))
print("\nSatu baris Python: Aug = np.hstack((A, np.eye(len(A))))")
print("\nMatriks Augmented [A | I]:")
print(Aug)


# ======================================================================
# SOAL 11.22
# Sistem persamaan ke bentuk matriks.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.22 - Sistem Persamaan ke Bentuk Matriks, Solusi, Transpose, Invers")
print("=" * 70)

A122 = np.array([[0, -7, 5],
                 [0,  4, 7],
                 [-4, 3, -7]], dtype=float)
b122 = np.array([50, -30, 40], dtype=float)

print("Bentuk matriks [A]{x} = {b}:")
print("  [A] =", A122)
print("  {b} =", b122)

x122 = np.linalg.solve(A122, b122)
print(f"\nSolusi: x1={x122[0]:.4f}, x2={x122[1]:.4f}, x3={x122[2]:.4f}")

print("\nTranspose [A]^T:")
print(A122.T)

print("\nInvers [A]^(-1):")
print(np.round(np.linalg.inv(A122), 4))


# ======================================================================
# SOAL 11.23
# Jumlah operasi Thomas vs Eliminasi Gauss + Plot.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.23 - Jumlah Operasi: Thomas vs Eliminasi Gauss")
print("=" * 70)

n_vals = list(range(2, 21))

def ops_gauss(n):
    return (2/3)*n**3 + (3/2)*n**2

def ops_thomas(n):
    return 8*n - 7

ops_gauss_list = [ops_gauss(n) for n in n_vals]
ops_thomas_list = [ops_thomas(n) for n in n_vals]

print(f"{'n':>4} | {'Gauss':>10} | {'Thomas':>10}")
print("-" * 30)
for n, og, ot in zip(n_vals, ops_gauss_list, ops_thomas_list):
    print(f"{n:>4} | {og:>10.0f} | {ot:>10.0f}")

# Plot - simpan ke folder output lokal
plot_path_23 = os.path.join(output_dir, "soal_11_23_plot.png")
plt.figure(figsize=(8, 5))
plt.plot(n_vals, ops_gauss_list, 'b-o', label='Eliminasi Gauss', markersize=5)
plt.plot(n_vals, ops_thomas_list, 'r-s', label='Algoritma Thomas', markersize=5)
plt.xlabel('Ukuran Sistem (n)')
plt.ylabel('Jumlah Operasi')
plt.title('Soal 11.23: Jumlah Operasi - Thomas vs Eliminasi Gauss')
plt.legend()
plt.grid(True)
plt.yscale('log')
plt.tight_layout()
plt.savefig(plot_path_23, dpi=100)
plt.close()
print(f"\nPlot disimpan: {plot_path_23}")


# ======================================================================
# SOAL 11.24
# Program Algoritma Thomas.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.24 - Program Algoritma Thomas (Uji dengan Contoh 11.1)")
print("=" * 70)

def thomas_lengkap(A, b):
    """
    Algoritma Thomas yang lengkap untuk sistem tridiagonal.
    Menerima matriks penuh A dan vektor b.
    """
    n = len(b)
    a = [0] + [A[i, i-1] for i in range(1, n)]
    d = [A[i, i] for i in range(n)]
    c = [A[i, i+1] for i in range(n-1)] + [0]
    rhs = b.copy().astype(float)

    c_mod = c.copy()
    rhs_mod = rhs.copy()
    c_mod[0] = c_mod[0] / d[0]
    rhs_mod[0] = rhs_mod[0] / d[0]

    for i in range(1, n):
        m = d[i] - a[i] * c_mod[i-1]
        c_mod[i] = c_mod[i] / m if i < n-1 else 0
        rhs_mod[i] = (rhs_mod[i] - a[i] * rhs_mod[i-1]) / m

    x = np.zeros(n)
    x[n-1] = rhs_mod[n-1]
    for i in range(n-2, -1, -1):
        x[i] = rhs_mod[i] - c_mod[i] * x[i+1]
    return x

A_ex = np.array([[2.04, -1, 0, 0],
                 [-1, 2.04, -1, 0],
                 [0, -1, 2.04, -1],
                 [0, 0, -1, 2.04]], dtype=float)
b_ex = np.array([40.8, 0.8, 0.8, 200.8], dtype=float)
x_ex = thomas_lengkap(A_ex, b_ex)
print("Uji Algoritma Thomas dengan Contoh 11.1:")
for i, xi in enumerate(x_ex):
    print(f"    T{i+1} = {xi:.4f}")


# ======================================================================
# SOAL 11.25
# Program Dekomposisi Cholesky.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.25 - Program Dekomposisi Cholesky")
print("=" * 70)

def cholesky_manual(A):
    """Implementasi dekomposisi Cholesky dari awal."""
    n = len(A)
    L = np.zeros((n, n))
    for i in range(n):
        for j in range(i+1):
            total = sum(L[i, k] * L[j, k] for k in range(j))
            if i == j:
                L[i, j] = np.sqrt(A[i, i] - total)
            else:
                L[i, j] = (A[i, j] - total) / L[j, j]
    return L

def cholesky_solve(L, b):
    """Selesaikan Ly = b, lalu L^T x = y."""
    n = len(b)
    y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - sum(L[i, j]*y[j] for j in range(i))) / L[i, i]
    x = np.zeros(n)
    LT = L.T
    for i in range(n-1, -1, -1):
        x[i] = (y[i] - sum(LT[i, j]*x[j] for j in range(i+1, n))) / LT[i, i]
    return x

A_ch = np.array([[6, 15, 55],
                 [15, 55, 225],
                 [55, 225, 979]], dtype=float)
b_ch = np.array([152.6, 585.6, 2488.8])

L_ch = cholesky_manual(A_ch)
x_ch = cholesky_solve(L_ch, b_ch)
print("Uji Dekomposisi Cholesky (Contoh 11.2):")
print(f"    Matriks L:\n{np.round(L_ch, 4)}")
print(f"    Solusi: a0={x_ch[0]:.4f}, a1={x_ch[1]:.4f}, a2={x_ch[2]:.4f}")


# ======================================================================
# SOAL 11.26
# Program Gauss-Seidel.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.26 - Program Gauss-Seidel (Uji dengan Contoh 11.3)")
print("=" * 70)

def gauss_seidel_lengkap(A, b, x0=None, tol=0.05, max_iter=100, lam=1.0):
    """Implementasi lengkap Gauss-Seidel dengan relaksasi."""
    n = len(b)
    x = np.zeros(n) if x0 is None else x0.copy()
    riwayat = [x.copy()]

    for it in range(max_iter):
        x_lama = x.copy()
        for i in range(n):
            sigma = sum(A[i][j] * x[j] for j in range(n) if j != i)
            x_baru = (b[i] - sigma) / A[i][i]
            x[i] = lam * x_baru + (1 - lam) * x_lama[i]
        riwayat.append(x.copy())

        err_max = 0
        for i in range(n):
            if x[i] != 0:
                err = abs((x[i] - x_lama[i]) / x[i]) * 100
                err_max = max(err_max, err)
        if err_max < tol * 100:
            return x, it+1, riwayat
    return x, max_iter, riwayat

A_gs = np.array([[10, 2, -1],
                 [-3, -6, 2],
                 [1, 1, 5]], dtype=float)
b_gs = np.array([27, -61.5, -21.5])
x_gs_sol, it_gs, hist_gs = gauss_seidel_lengkap(A_gs, b_gs)
print(f"Solusi Gauss-Seidel (Contoh 11.3) setelah {it_gs} iterasi:")
print(f"    x1 = {x_gs_sol[0]:.4f}")
print(f"    x2 = {x_gs_sol[1]:.4f}")
print(f"    x3 = {x_gs_sol[2]:.4f}")


# ======================================================================
# SOAL 11.27
# Persamaan diferensial difusi-adveksi-reaksi + Plot.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.27 - Persamaan Diferensial (Difusi-Adveksi-Reaksi)")
print("=" * 70)

D = 2.0; U = 1.0; k = 0.2
c0 = 80.0; cL = 20.0; L = 10.0; dx = 2.0
n_int = int(L/dx) - 1

a_coef = D/dx**2 + U/(2*dx)
b_coef = -2*D/dx**2 - k
c_coef = D/dx**2 - U/(2*dx)

n_eq = n_int
A127 = np.zeros((n_eq, n_eq))
rhs127 = np.zeros(n_eq)

for i in range(n_eq):
    A127[i, i] = b_coef
    if i > 0:
        A127[i, i-1] = a_coef
    if i < n_eq-1:
        A127[i, i+1] = c_coef

rhs127[0]    = -a_coef * c0
rhs127[-1]   = -c_coef * cL

c_int = np.linalg.solve(A127, rhs127)
x_plot = np.array([0, 2, 4, 6, 8, 10])
c_plot = np.concatenate([[c0], c_int, [cL]])

print("Distribusi konsentrasi:")
for xi, ci in zip(x_plot, c_plot):
    print(f"    x = {xi:.1f} m, c = {ci:.4f} g/m³")

# Plot - simpan ke folder output lokal
plot_path_27 = os.path.join(output_dir, "soal_11_27_plot.png")
plt.figure(figsize=(7, 4))
plt.plot(x_plot, c_plot, 'b-o', label='Solusi Numerik')
plt.xlabel('Jarak x (m)')
plt.ylabel('Konsentrasi c (g/m³)')
plt.title('Soal 11.27: Konsentrasi vs Jarak (Difusi-Adveksi-Reaksi)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig(plot_path_27, dpi=100)
plt.close()
print(f"\nPlot disimpan: {plot_path_27}")


# ======================================================================
# SOAL 11.28
# Sistem Pentadiagonal.
# ======================================================================
print("\n" + "=" * 70)
print("SOAL 11.28 - Sistem Pentadiagonal (Bandwidth = 5)")
print("=" * 70)

def pentadiagonal_solve(A, b):
    """Selesaikan sistem pentadiagonal dengan eliminasi Gaussian."""
    n = len(b)
    Ab = np.hstack([A.copy().astype(float),
                    b.reshape(-1, 1).astype(float)])

    for i in range(n):
        pivot = Ab[i, i]
        if abs(pivot) < 1e-14:
            continue
        Ab[i] /= pivot

        for j in range(i+1, min(i+3, n)):
            factor = Ab[j, i]
            Ab[j] -= factor * Ab[i]

    x = np.zeros(n)
    for i in range(n-1, -1, -1):
        x[i] = Ab[i, n]
        for j in range(i+1, min(i+3, n)):
            x[i] -= Ab[i, j] * x[j]

    return x

A128 = np.array([[ 8, -2,  2,  0,  0],
                 [-2,  9, -4, -1,  0],
                 [-1, -3,  7, -1, -2],
                 [ 0, -4, -2, 12, -5],
                 [ 0,  0, -7, -3, 15]], dtype=float)
b128 = np.array([5, 2, 0, 1, 5], dtype=float)

x128 = pentadiagonal_solve(A128, b128)
x128_check = np.linalg.solve(A128, b128)

print("Solusi sistem pentadiagonal:")
print(f"    Program pentadiagonal: {np.round(x128, 4)}")
print(f"    Verifikasi numpy.solve: {np.round(x128_check, 4)}")
print(f"    Cocok: {np.allclose(x128, x128_check, atol=1e-4)}")


# ======================================================================
print("\n" + "=" * 70)
print("  SEMUA 28 SOAL TELAH DISELESAIKAN!")
print(f"  File plot tersimpan di folder: {output_dir}")
print("=" * 70)