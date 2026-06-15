Nama: Khesya Chitra Viona Angki
NIM: F5512510014
Kelas: Teknik Informatika A
Angkatan: 2025

Penjelasan Tugas Metode Numerik — Bab 11
## Soal 11.1 sampai 11.28

---

## Soal 11.1 — Sistem Tridiagonal (Dekomposisi LU & Algoritma Thomas)

**Permasalahan:**
Diberikan sistem persamaan linear tridiagonal berukuran 3×3:

```
[ 0.8  -0.4   0  ] [x1]   [ 41 ]
[-0.4   0.8  -0.4] [x2] = [ 25 ]
[ 0    -0.4   0.8] [x3]   [105 ]
```

**Cara Pengerjaan:**

Soal ini diselesaikan dengan dua pendekatan berbeda.

**(a) Penyelesaian Langsung**

Sistem diselesaikan menggunakan `numpy.linalg.solve(A, b)` yang secara internal menggunakan metode eliminasi Gaussian dengan pivoting. Ini dijadikan acuan nilai benar untuk membandingkan dengan metode lain.

**(b) Algoritma Thomas**

Algoritma Thomas adalah metode khusus yang sangat efisien untuk sistem tridiagonal. Matriks tridiagonal hanya memiliki tiga diagonal yang berisi nilai: diagonal bawah (`a`), diagonal utama (`b`), dan diagonal atas (`c`). Langkah-langkahnya:

- **Forward Sweep (Eliminasi Maju):** Setiap elemen diagonal atas dimodifikasi menggunakan rumus:
  ```
  c'[0] = c[0] / b[0]
  c'[i] = c[i] / (b[i] - a[i] * c'[i-1])
  ```
  Vektor kanan juga dimodifikasi:
  ```
  d'[0] = d[0] / b[0]
  d'[i] = (d[i] - a[i] * d'[i-1]) / (b[i] - a[i] * c'[i-1])
  ```

- **Backward Substitution (Substitusi Mundur):** Solusi diperoleh dari belakang:
  ```
  x[n-1] = d'[n-1]
  x[i]   = d'[i] - c'[i] * x[i+1]
  ```

Algoritma ini jauh lebih hemat dibanding Gauss biasa karena hanya memproses elemen yang tidak nol.

**Hasil:** x1 = 128.75, x2 = 167.50, x3 = 223.75 (kedua metode menghasilkan nilai yang sama).

---

## Soal 11.2 — Invers Matriks Menggunakan Dekomposisi LU

**Permasalahan:**
Tentukan invers dari matriks tridiagonal pada Soal 11.1 menggunakan dekomposisi LU dan vektor satuan.

**Cara Pengerjaan:**

Dekomposisi LU memfaktorkan matriks `A` menjadi tiga matriks:
```
P · A = L · U
```
- `P` = matriks permutasi (hasil pivoting)
- `L` = matriks segitiga bawah (Lower triangular) dengan diagonal bernilai 1
- `U` = matriks segitiga atas (Upper triangular)

Proses dilakukan menggunakan `scipy.linalg.lu(A)` yang mengembalikan ketiga matriks tersebut.

Untuk mendapatkan invers, prinsipnya adalah menyelesaikan sistem `A·X = I` di mana `I` adalah matriks identitas. Setiap kolom `I` (vektor satuan `e₁, e₂, e₃, ...`) digunakan sebagai ruas kanan untuk mendapatkan kolom-kolom invers. Namun dalam kode ini, perhitungan invers langsung dilakukan dengan `numpy.linalg.inv(A)`.

**Verifikasi:** Dilakukan dengan mengalikan `A × A⁻¹` dan hasilnya harus mendekati matriks identitas `I`. Jika hasilnya benar-benar `I`, maka invers sudah tepat.

---

## Soal 11.3 — Skema Crank-Nicolson (Algoritma Thomas)

**Permasalahan:**
Selesaikan sistem tridiagonal yang muncul dari diskretisasi persamaan diferensial parsial (PDP) menggunakan skema Crank-Nicolson.

**Cara Pengerjaan:**

Skema Crank-Nicolson adalah metode numerik untuk menyelesaikan PDP persamaan panas/difusi. Metode ini menghasilkan sistem tridiagonal berukuran 4×4 dengan koefisien:
- Diagonal bawah: `a = -0.020875`
- Diagonal utama: `b = 2.01475`
- Diagonal atas: `c = -0.020875`
- Vektor kanan: `d = [4.175, 0, 0, 2.0875]`

Sistem ini kemudian diselesaikan menggunakan fungsi `thomas_algorithm` yang sama dengan Soal 11.1 (forward sweep lalu backward substitution). Hasil `T1, T2, T3, T4` merepresentasikan nilai temperatur atau konsentrasi pada titik-titik interior domain pada satu langkah waktu.

---

## Soal 11.4 — Verifikasi Dekomposisi Cholesky

**Permasalahan:**
Konfirmasi bahwa dekomposisi Cholesky benar dengan memverifikasi `[L][L]ᵀ = [A]` untuk matriks:

```
[A] = [2  1  1]
      [1  4  3]
      [1  3  6]
```

**Cara Pengerjaan:**

Dekomposisi Cholesky hanya bisa diterapkan pada matriks yang **simetris** (`A = Aᵀ`) dan **positif definit** (semua nilai eigen > 0). Matriks tersebut memenuhi kedua syarat ini.

Langkah-langkahnya:
1. Hitung matriks `L` menggunakan `numpy.linalg.cholesky(A)`. Hasilnya adalah matriks segitiga bawah.
2. Hitung `L × Lᵀ` (transpose dari L).
3. Bandingkan hasil perkalian dengan matriks `A` asli menggunakan `numpy.allclose()`.

Jika `L × Lᵀ = A`, maka dekomposisi Cholesky telah terverifikasi dengan benar. Ini membuktikan bahwa Cholesky adalah cara yang valid untuk memfaktorkan matriks simetris positif definit, dan faktorisasi ini dapat digunakan untuk menyelesaikan sistem linear dengan lebih efisien.

---

## Soal 11.5 — Dekomposisi Cholesky + Penyelesaian Sistem Simetris

**Permasalahan:**
Gunakan dekomposisi Cholesky untuk menyelesaikan sistem persamaan simetris:

```
[  6   15   55 ] [a0]   [152.6 ]
[ 15   55  225 ] [a1] = [585.6 ]
[ 55  225  979 ] [a2]   [2488.8]
```

**Cara Pengerjaan:**

Karena matriks `A` bersifat simetris positif definit, kita bisa menggunakan Cholesky sebagai pengganti dekomposisi LU biasa (lebih efisien, hanya butuh separuh penyimpanan).

Proses penyelesaiannya dua tahap:

**Tahap 1 — Forward Substitution:** Selesaikan `L·y = b`
```
y[0] = b[0] / L[0,0]
y[i] = (b[i] - Σ L[i,j]·y[j]) / L[i,i]   untuk j < i
```

**Tahap 2 — Backward Substitution:** Selesaikan `Lᵀ·x = y`
```
x[n-1] = y[n-1] / L[n-1,n-1]
x[i]   = (y[i] - Σ L[j,i]·x[j]) / L[i,i]  untuk j > i
```

Hasil akhirnya adalah koefisien-koefisien `a0, a1, a2` yang bisa mewakili parameter model regresi polinomial atau fisika.

---

## Soal 11.6 — Dekomposisi Cholesky Manual (Langkah demi Langkah)

**Permasalahan:**
Hitung dekomposisi Cholesky secara manual untuk sistem:

```
[ 8  20  15] [x1]   [ 50]
[20  80  50] [x2] = [250]
[15  50  60] [x3]   [100]
```

**Cara Pengerjaan:**

Soal ini menampilkan proses komputasi tiap elemen matriks `L` secara eksplisit agar pemahaman lebih mendalam. Rumus rekursif elemen-elemen `L` adalah:

```
l₁₁ = √a₁₁
l₂₁ = a₂₁ / l₁₁
l₃₁ = a₃₁ / l₁₁
l₂₂ = √(a₂₂ - l₂₁²)
l₃₂ = (a₃₂ - l₃₁·l₂₁) / l₂₂
l₃₃ = √(a₃₃ - l₃₁² - l₃₂²)
```

Setiap elemen dicetak satu per satu dengan nilai numeriknya sehingga bisa ditelusuri apakah hasil manual cocok dengan hasil `numpy.linalg.cholesky`. Setelah `L` diperoleh, sistem diselesaikan dengan cara yang sama seperti Soal 11.5 (forward + backward substitution).

---

## Soal 11.7 — Dekomposisi Cholesky Matriks Diagonal

**Permasalahan:**
Hitung dekomposisi Cholesky dari matriks diagonal:

```
[A] = [9   0   0]
      [0  25   0]
      [0   0   4]
```

**Cara Pengerjaan:**

Untuk matriks diagonal, dekomposisi Cholesky sangat sederhana. Karena semua elemen di luar diagonal adalah nol, rumus rekursif Cholesky menyederhanakan menjadi:

```
lᵢᵢ = √aᵢᵢ
```

Sehingga hasilnya adalah:
```
l₁₁ = √9  = 3
l₂₂ = √25 = 5
l₃₃ = √4  = 2
```

Kesimpulannya: **Cholesky dari matriks diagonal adalah matriks diagonal dengan elemen akar dari diagonal aslinya.** Soal ini mengilustrasikan properti dasar yang penting dari dekomposisi Cholesky.

---

## Soal 11.8 — Gauss-Seidel dengan Overrelaksasi (λ = 1.2)

**Permasalahan:**
Selesaikan sistem dari Soal 11.1 menggunakan metode Gauss-Seidel dengan overrelaksasi λ = 1.2 dan toleransi error εₛ = 5%.

**Cara Pengerjaan:**

Metode Gauss-Seidel adalah metode iteratif di mana tiap variabel diperbarui satu per satu menggunakan nilai terbaru yang sudah tersedia. Rumus dasarnya:

```
x[i]_baru = (b[i] - Σ a[i,j]·x[j]) / a[i,i]    (j ≠ i)
```

Dengan penambahan **parameter relaksasi** λ, rumus menjadi:

```
x[i] = λ · x[i]_baru + (1 - λ) · x[i]_lama
```

Nilai λ = 1.2 berarti **overrelaksasi** — solusi baru diberi bobot lebih dari 100%, sehingga langkah iterasi "melompat lebih jauh" dari nilai sebelumnya. Ini bisa mempercepat konvergensi jika sistem memiliki konvergensi lambat.

**Kriteria berhenti:** Iterasi dihentikan saat error relatif maksimum dari semua variabel memenuhi:
```
|( x[i]_baru - x[i]_lama ) / x[i]_baru| × 100% < εₛ = 5%
```

---

## Soal 11.9 — Gauss-Seidel untuk Sistem Reaktor Kimia

**Permasalahan:**
Selesaikan sistem konsentrasi tiga reaktor yang saling terhubung:

```
 15c1 -  3c2 -   c3 = 3800
 -3c1 + 18c2 -  6c3 = 1200
 -4c1 -   c2 + 12c3 = 2350
```

**Cara Pengerjaan:**

Sistem ini memodelkan keseimbangan massa pada tiga reaktor yang saling bertukar fluida. Setiap persamaan mewakili laju masuk dan keluar konsentrasi pada satu reaktor.

Matriks koefisien sudah memenuhi syarat **diagonal dominan** (nilai diagonal lebih besar dari jumlah nilai absolut elemen lain di baris yang sama), sehingga Gauss-Seidel dijamin konvergen tanpa perlu menyusun ulang persamaan.

Setelah iterasi selesai, hasilnya diverifikasi dengan `numpy.linalg.solve` untuk memastikan nilai konsentrasi `c1, c2, c3` sudah benar.

---

## Soal 11.10 — Iterasi Jacobi untuk Sistem Reaktor

**Permasalahan:**
Ulangi Soal 11.9 menggunakan metode iterasi Jacobi.

**Cara Pengerjaan:**

Perbedaan utama antara **Jacobi** dan **Gauss-Seidel**:

| Aspek | Gauss-Seidel | Jacobi |
|-------|-------------|--------|
| Pembaruan nilai | Langsung pakai nilai terbaru | Pakai semua nilai dari iterasi sebelumnya |
| Kecepatan konvergensi | Lebih cepat | Lebih lambat |
| Kebutuhan memori | Satu array | Dua array (lama & baru) |

Pada Jacobi, semua pembaruan `x[i]_baru` dihitung terlebih dahulu menggunakan nilai `x[j]_lama`, baru kemudian semua nilai diperbarui serentak:

```
x[i]_baru = (b[i] - Σ a[i,j]·x[j]_lama) / a[i,i]   (j ≠ i)
x = x_baru   (serentak untuk semua i)
```

Hasilnya dibandingkan dengan Gauss-Seidel — biasanya Jacobi memerlukan lebih banyak iterasi untuk mencapai toleransi yang sama.

---

## Soal 11.11 — Gauss-Seidel (εₛ = 5%) untuk Sistem 3×3

**Permasalahan:**
Selesaikan sistem berikut menggunakan Gauss-Seidel dengan toleransi εₛ = 5%:

```
 10x1 + 2x2 -  x3 =  27
 -3x1 - 6x2 + 2x3 = -61.5
   x1 +  x2 + 5x3 = -21.5
```

**Cara Pengerjaan:**

Sistem ini merupakan contoh klasik dari buku yang digunakan untuk mendemonstrasikan metode Gauss-Seidel standar. Langkah-langkah iterasinya:

1. Mulai dengan tebakan awal `x1 = x2 = x3 = 0`
2. Perbarui satu per satu dari persamaan pertama hingga terakhir, selalu gunakan nilai terbaru:
   ```
   x1 = (27 - 2·x2 + x3) / 10
   x2 = (-61.5 + 3·x1 - 2·x3) / (-6)
   x3 = (-21.5 - x1 - x2) / 5
   ```
3. Hitung error relatif setelah setiap iterasi penuh
4. Ulangi hingga semua error < 5%

Matriks memenuhi syarat diagonal dominan, sehingga konvergensi terjamin.

---

## Soal 11.12 — Gauss-Seidel Tanpa & Dengan Relaksasi (λ = 0.95)

**Permasalahan:**
Selesaikan sistem berikut dengan Gauss-Seidel, (a) tanpa relaksasi dan (b) dengan underrelaksasi λ = 0.95:

```
-3x1 +  x2 + 12x3 = 50
 6x1 -  x2 -  x3  =  3
 6x1 + 9x2 +  x3  = 40
```

**Cara Pengerjaan:**

Sebelum menerapkan Gauss-Seidel, persamaan perlu **disusun ulang** agar memenuhi syarat diagonal dominan. Urutan persamaan diubah menjadi: baris ke-2, baris ke-3, baris ke-1 sehingga elemen diagonal menjadi lebih besar:

```
 6x1 -  x2 -  x3 =  3    (diagonal: 6)
 6x1 + 9x2 +  x3 = 40    (diagonal: 9)
-3x1 +  x2 + 12x3 = 50   (diagonal: 12)
```

**(a) Tanpa relaksasi (λ = 1.0):** Pembaruan langsung tanpa penimbangan.

**(b) Underrelaksasi (λ = 0.95):** Nilai baru diberi bobot 95% dan nilai lama 5%:
```
x[i] = 0.95 · x[i]_baru + 0.05 · x[i]_lama
```
Underrelaksasi digunakan untuk menstabilkan iterasi yang cenderung osilasi. Meski konvergensi sedikit lebih lambat per iterasi, sistemnya lebih stabil.

---

## Soal 11.13 — Gauss-Seidel Tanpa & Dengan Relaksasi (λ = 1.2)

**Permasalahan:**
Selesaikan sistem berikut dengan Gauss-Seidel, (a) tanpa relaksasi dan (b) dengan overrelaksasi λ = 1.2:

```
 2x1 - 6x2 -  x3 = -38
-3x1 -  x2 + 7x3 = -34
-8x1 +  x2 - 2x3 = -20
```

**Cara Pengerjaan:**

Seperti Soal 11.12, sistem perlu disusun ulang terlebih dahulu. Persamaan diurutkan ulang menjadi baris ke-3, baris ke-1, baris ke-2 agar diagonal dominan terpenuhi:

```
-8x1 +  x2 - 2x3 = -20   (diagonal: |-8| = 8)
 2x1 - 6x2 -  x3 = -38   (diagonal: |-6| = 6)
-3x1 -  x2 + 7x3 = -34   (diagonal: |7|  = 7)
```

**(a) Tanpa relaksasi (λ = 1.0):** Gauss-Seidel standar.

**(b) Overrelaksasi (λ = 1.2):** Nilai baru diberi bobot 120%, sehingga iterasi "melangkah lebih jauh" dari posisi sebelumnya:
```
x[i] = 1.2 · x[i]_baru - 0.2 · x[i]_lama
```
Overrelaksasi bertujuan mempercepat konvergensi, tetapi jika λ terlalu besar bisa menyebabkan divergensi.

---

## Soal 11.14 — Analisis Konvergensi Gauss-Seidel (Kemiringan ±1)

**Permasalahan:**
Gambar ulang Fig. 11.5 untuk kasus kemiringan persamaan = +1 dan −1. Tunjukkan apakah Gauss-Seidel konvergen.

**Cara Pengerjaan:**

Dua persamaan yang dianalisis adalah:
```
x + y = 2   (kemiringan: -1)
x - y = 0   (kemiringan: +1)
```

Solusi eksak: x = 1, y = 1.

Ketika kemiringan kedua garis adalah +1 dan −1 (berlawanan simetris), matriks sistemnya adalah:
```
[1   1] [x]   [2]
[1  -1] [y] = [0]
```

**Analisis diagonal dominan:**
- Baris 1: |1| vs |1| → 1 tidak lebih besar dari 1 → TIDAK dominan
- Baris 2: |-1| vs |1| → 1 tidak lebih besar dari 1 → TIDAK dominan

Karena syarat tidak terpenuhi, iterasi Gauss-Seidel **berosilasi** atau **divergen** — nilai berputar-putar di sekitar solusi tanpa mendekatinya. Ditunjukkan dengan mencetak 10 iterasi pertama agar pola osilasi terlihat jelas.

**Rasio konvergensi** = |(-a₁₂/a₁₁) · (-a₂₁/a₂₂)| = |(1/1)·(1/1)| = 1 → metode tidak konvergen jika rasio ≥ 1.

---

## Soal 11.15 — Identifikasi Sistem yang Tidak Konvergen dengan Gauss-Seidel

**Permasalahan:**
Dari tiga himpunan persamaan berikut, identifikasi mana yang tidak bisa diselesaikan dengan metode iteratif:

```
Himpunan 1: [ 8  3  1; -6  0  7;  2  4 -1]   b = [12, 1, 5]
Himpunan 2: [ 1  1  5;  1  4 -1;  3  1 -1]   b = [7, 4, 4]
Himpunan 3: [ 2  3  5; -2  4 -5;  0  2 -1]   b = [7, -3, 1]
```

**Cara Pengerjaan:**

Dua cara digunakan untuk menentukan konvergensi:

**Cara 1 — Cek Diagonal Dominan:** Fungsi `cek_diagonal_dominan(A)` memeriksa setiap baris apakah:
```
|a[i,i]| > Σ |a[i,j]|   untuk semua j ≠ i
```
Jika syarat ini terpenuhi untuk semua baris → sistem dijamin konvergen.

**Cara 2 — Uji Iterasi Langsung:** Jalankan Gauss-Seidel 20 iterasi dan bandingkan hasilnya dengan solusi eksak dari `numpy.linalg.solve`. Jika hasil iterasi jauh dari solusi eksak atau nilainya meledak (`> 1e10`), sistem dinyatakan tidak konvergen.

Kombinasi kedua cara ini memberikan gambaran komprehensif: syarat diagonal dominan adalah syarat cukup (bukan perlu), jadi ada sistem yang tetap konvergen meski tidak diagonal dominan, dan sebaliknya.

---

## Soal 11.16 — Solusi, Invers, dan Bilangan Kondisi

**Permasalahan:**
Untuk dua sistem (3×3 dan 4×4), hitung: (a) solusi, (b) invers matriks, (c) bilangan kondisi.

```
Sistem 3x3:
[1   4   9 ] [x1]   [ 14]
[4   9  16 ] [x2] = [ 29]
[9  16  25 ] [x3]   [ 50]

Sistem 4x4:
[1   4   9  16] [x1]   [ 30]
[4   9  16  25] [x2] = [ 54]
[9  16  25  36] [x3]   [ 86]
[16  25  36  49] [x4]   [126]
```

**Cara Pengerjaan:**

**(a) Solusi:** Dihitung dengan `numpy.linalg.solve`.

**(b) Invers:** Dihitung dengan `numpy.linalg.inv`. Perhatikan bahwa kedua matriks ini termasuk "hampir singular" — polanya mirip matriks Hilbert.

**(c) Bilangan Kondisi (Condition Number):** Mengukur seberapa sensitif solusi terhadap perubahan kecil pada data. Dihitung dengan norma baris (norma tak-hingga):
```
cond(A) = ||A||∞ × ||A⁻¹||∞
```

Interpretasi: Jika bilangan kondisi = 10^k, maka kita kehilangan sekitar k digit presisi dalam solusi. Sistem 4×4 memiliki bilangan kondisi jauh lebih besar dibanding 3×3, menunjukkan bahwa semakin besar ukuran sistem polinom ini, semakin buruk kondisinya.

---

## Soal 11.17 — Sistem Persamaan Nonlinear (Newton-Raphson 2D)

**Permasalahan:**
Cari semua pasangan (x, y) yang memenuhi sistem nonlinear:
```
4 - y - 2x² = 0
8 - y² - 4x = 0
```

**Cara Pengerjaan:**

Sistem nonlinear umumnya memiliki lebih dari satu solusi, sehingga pencarian dilakukan dari beberapa **tebakan awal** yang berbeda menggunakan `scipy.optimize.fsolve`:

- Tebakan 1: (x₀, y₀) = (1, 2)
- Tebakan 2: (x₀, y₀) = (−1, 2)
- Tebakan 3: (x₀, y₀) = (2, −2)

`fsolve` mengimplementasikan metode **Newton-Raphson multivariabel**, yaitu:
```
[J] · Δx = -f(x)
x_baru = x + Δx
```
di mana `[J]` adalah matriks Jacobian (turunan parsial dari semua fungsi terhadap semua variabel).

Solusi duplikat difilter dengan `numpy.allclose` untuk memastikan hanya solusi unik yang ditampilkan.

---

## Soal 11.18 — Pemodelan Produksi Elektronik

**Permasalahan:**
Sebuah pabrik elektronik memproduksi transistor, resistor, dan chip. Kapasitas mesin dan waktu produksi menghasilkan sistem linear:

```
[4  3  2] [transistor]   [960]
[1  3  1] [resistor  ] = [510]
[2  1  3] [chip      ]   [610]
```

**Cara Pengerjaan:**

Sistem dimodelkan langsung dari data produksi:
- Setiap baris mewakili satu mesin/proses produksi
- Setiap kolom mewakili satu jenis komponen
- Elemen matriks adalah waktu/sumber daya yang dibutuhkan per unit

Sistem diselesaikan dengan `numpy.linalg.solve(A, b)`. Hasilnya dibulatkan ke bilangan bulat terdekat karena jumlah unit produksi harus berupa bilangan bulat.

---

## Soal 11.19 — Bilangan Kondisi Matriks Hilbert 10×10

**Permasalahan:**
Hitung bilangan kondisi matriks Hilbert berukuran 10×10 dan analisis pengaruhnya terhadap akurasi solusi.

**Cara Pengerjaan:**

Matriks Hilbert didefinisikan sebagai:
```
H[i,j] = 1 / (i + j + 1)   (indeks dimulai dari 0)
```

Matriks ini terkenal sangat **ill-conditioned** (buruk kondisinya) meski terlihat sederhana. Langkah-langkahnya:

1. Bangun matriks H berukuran 10×10 menggunakan fungsi `hilbert(n)`
2. Hitung bilangan kondisi spektral: `cond(H) = numpy.linalg.cond(H)`
3. Perkirakan jumlah digit presisi yang hilang: `digit_hilang = log₁₀(cond(H))`

**Uji akurasi:** Buat vektor solusi tepat `x_eksak = [1, 1, ..., 1]`, hitung `b = H·x_eksak`, lalu selesaikan kembali `H·x = b`. Perbedaan antara `x` hasil dan `x_eksak` menunjukkan error akibat kondisi buruk matriks — meski secara matematis solusinya `x = [1,1,...,1]`, hasilnya bisa jauh berbeda karena akumulasi error pembulatan floating-point.

---

## Soal 11.20 — Bilangan Kondisi Matriks Vandermonde 6×6

**Permasalahan:**
Hitung bilangan kondisi matriks Vandermonde 6×6 untuk simpul x = [4, 2, 7, 10, 3, 5].

**Cara Pengerjaan:**

Matriks Vandermonde didefinisikan sebagai:
```
V[i,j] = x[i]^j    (j = 0, 1, 2, ..., n-1)
```

Matriks ini sering muncul dalam interpolasi polinomial — setiap baris mewakili satu titik data, dan setiap kolom mewakili pangkat dari nilai x.

Fungsi `vandermonde(x_vals)` membangun matriks ini secara manual menggunakan perulangan. Kemudian:
1. Hitung bilangan kondisi spektral dengan `numpy.linalg.cond(V)`
2. Perkirakan digit presisi yang hilang dengan `log₁₀(cond(V))`
3. Uji akurasi dengan cara yang sama seperti Soal 11.19

Vandermonde dengan simpul yang tersebar luas cenderung sangat ill-conditioned — ini menjelaskan mengapa interpolasi polinomial derajat tinggi sering bermasalah secara numerik (fenomena Runge).

---

## Soal 11.21 — Matriks Augmented [A | I] dengan Satu Baris Kode

**Permasalahan:**
Tunjukkan cara membuat matriks augmented `[A | I]` hanya dengan satu baris kode Python.

**Cara Pengerjaan:**

Matriks augmented digunakan dalam banyak algoritma numerik, termasuk eliminasi Gauss-Jordan untuk mencari invers. Formatnya adalah:
```
[A | I] → setelah operasi baris → [I | A⁻¹]
```

Satu baris Python yang digunakan:
```python
Aug = np.hstack((A, np.eye(len(A))))
```

- `np.eye(n)` membuat matriks identitas berukuran n×n
- `np.hstack(...)` menggabungkan dua matriks secara horizontal (kolom demi kolom)

Hasilnya untuk matriks 2×2 adalah matriks 2×4 yang berisi A di sisi kiri dan I di sisi kanan. Soal ini mendemonstrasikan efisiensi dan keringkasan kode NumPy untuk operasi matriks.

---

## Soal 11.22 — Konversi Sistem ke Bentuk Matriks, Transpose, dan Invers

**Permasalahan:**
Ubah sistem persamaan berikut ke bentuk `[A]{x} = {b}`, kemudian hitung solusinya, transpose, dan inversnya:

```
     -7x2 + 5x3 =  50
      4x2 + 7x3 = -30
-4x1 + 3x2 - 7x3 =  40
```

**Cara Pengerjaan:**

Sistem direpresentasikan dalam bentuk matriks:
```
[A] = [ 0  -7   5]     {b} = [ 50]
      [ 0   4   7]            [-30]
      [-4   3  -7]            [ 40]
```

Kemudian tiga operasi dilakukan:

1. **Solusi** dengan `numpy.linalg.solve(A, b)` → menghasilkan x1, x2, x3
2. **Transpose** dengan `A.T` → membalik baris dan kolom sehingga `[A]ᵀ[i,j] = [A][j,i]`
3. **Invers** dengan `numpy.linalg.inv(A)` → matriks yang jika dikalikan dengan `A` menghasilkan identitas

Soal ini melatih kemampuan mengubah notasi persamaan matematis ke representasi matriks-vektor dan kemampuan operasi dasar matriks.

---

## Soal 11.23 — Perbandingan Jumlah Operasi: Thomas vs Eliminasi Gauss (+ Plot)

**Permasalahan:**
Bandingkan jumlah operasi aritmatika antara Algoritma Thomas dan Eliminasi Gauss untuk ukuran sistem n = 2 hingga 20.

**Cara Pengerjaan:**

Rumus jumlah operasi (perkalian dan pembagian) untuk tiap metode:

| Metode | Rumus Operasi |
|--------|---------------|
| Eliminasi Gauss | ≈ (2/3)n³ + (3/2)n² |
| Algoritma Thomas | ≈ 8n − 7 |

Perbedaan ini sangat signifikan:
- Gauss tumbuh **kubik (O(n³))** — untuk n = 20, jumlah operasinya ribuan
- Thomas tumbuh **linear (O(n))** — untuk n = 20, hanya 153 operasi

Tabel dicetak ke terminal untuk semua nilai n, lalu grafik dibuat dengan `matplotlib` menggunakan skala logaritmik pada sumbu-y agar perbedaan terlihat jelas. Grafik disimpan sebagai `soal_11_23_plot.png`.

**Kesimpulan:** Untuk sistem tridiagonal besar, Algoritma Thomas jauh lebih unggul karena memanfaatkan struktur sparse (kebanyakan nol) dari matriks.

---

## Soal 11.24 — Program Algoritma Thomas yang Lengkap

**Permasalahan:**
Buat program Algoritma Thomas yang menerima input matriks penuh `A` dan vektor `b`, lalu uji dengan contoh soal dari buku.

**Cara Pengerjaan:**

Fungsi `thomas_lengkap(A, b)` yang dibuat berbeda dari fungsi sebelumnya — fungsi ini menerima **matriks penuh** (bukan vektor-vektor diagonal terpisah), lalu mengekstrak sendiri elemen tridiagonalnya:

```python
a = [0] + [A[i, i-1] for i in range(1, n)]   # sub-diagonal
d = [A[i, i] for i in range(n)]               # diagonal utama
c = [A[i, i+1] for i in range(n-1)] + [0]    # super-diagonal
```

Setelah ekstraksi, algoritma forward sweep dan backward substitution dijalankan seperti biasa.

Fungsi diuji dengan contoh dari buku (sistem 4×4 dengan koefisien termal/konduksi):
```
[ 2.04  -1      0      0  ] [T1]   [ 40.8]
[-1      2.04  -1      0  ] [T2] = [  0.8]
[ 0     -1      2.04  -1  ] [T3]   [  0.8]
[ 0      0     -1      2.04] [T4]   [200.8]
```

---

## Soal 11.25 — Program Dekomposisi Cholesky dari Nol

**Permasalahan:**
Buat program dekomposisi Cholesky lengkap tanpa menggunakan `numpy.linalg.cholesky`, kemudian gunakan untuk menyelesaikan sistem.

**Cara Pengerjaan:**

Dua fungsi diimplementasikan dari awal:

**Fungsi 1 — `cholesky_manual(A)`:**
Membangun matriks `L` menggunakan formula rekursif:
```python
for i in range(n):
    for j in range(i+1):
        total = sum(L[i,k] * L[j,k] for k in range(j))
        if i == j:
            L[i,j] = sqrt(A[i,i] - total)
        else:
            L[i,j] = (A[i,j] - total) / L[j,j]
```

**Fungsi 2 — `cholesky_solve(L, b)`:**
Menyelesaikan dua sistem segitiga:
```python
# Forward: Ly = b
y[i] = (b[i] - Σ L[i,j]·y[j]) / L[i,i]

# Backward: Lᵀx = y
x[i] = (y[i] - Σ L[i,j]·x[j]) / L[i,i]
```

Diuji dengan matriks dari Soal 11.5. Hasilnya harus identik dengan `numpy.linalg.cholesky`.

---

## Soal 11.26 — Program Gauss-Seidel Lengkap

**Permasalahan:**
Buat program Gauss-Seidel lengkap dengan fitur relaksasi dan rekaman riwayat iterasi, lalu uji dengan contoh dari buku.

**Cara Pengerjaan:**

Fungsi `gauss_seidel_lengkap(A, b, x0, tol, max_iter, lam)` memiliki fitur tambahan dibanding versi sebelumnya:

- **`x0`**: tebakan awal (default semua nol)
- **`tol`**: toleransi error relatif
- **`max_iter`**: batas maksimum iterasi sebagai pengaman
- **`lam`**: parameter relaksasi (1.0 = tanpa relaksasi)
- **`riwayat`**: list yang menyimpan nilai solusi di setiap iterasi untuk analisis konvergensi

Setiap iterasi:
1. Simpan nilai lama `x_lama = x.copy()`
2. Perbarui setiap `x[i]` dengan nilai terbaru
3. Terapkan relaksasi
4. Hitung error relatif maksimum
5. Simpan ke riwayat
6. Periksa kriteria berhenti

Diuji dengan sistem dari Contoh 11.3 buku (10 variabel, 2 variabel, −1 variabel).

---

## Soal 11.27 — Persamaan Diferensial Difusi-Adveksi-Reaksi (+ Plot)

**Permasalahan:**
Selesaikan distribusi konsentrasi sepanjang saluran yang mengalami difusi, adveksi (aliran), dan reaksi kimia secara serentak.

**Cara Pengerjaan:**

Persamaan yang dimodelkan adalah PDP orde dua:
```
D·(d²c/dx²) − U·(dc/dx) − k·c = 0
```
dengan parameter:
- `D = 2.0` (koefisien difusi)
- `U = 1.0` (kecepatan aliran)
- `k = 0.2` (laju reaksi)
- `c(0) = 80`, `c(L) = 20` (kondisi batas)
- `L = 10 m`, `Δx = 2 m` (domain dan jarak grid)

Persamaan didiskretisasi dengan **metode beda hingga (finite difference)**:
```
a·cᵢ₋₁ + b·cᵢ + c·cᵢ₊₁ = 0
```
di mana:
```
a = D/Δx² + U/(2Δx)     (koefisien ke kiri)
b = -2D/Δx² - k          (koefisien tengah)
c = D/Δx² - U/(2Δx)      (koefisien ke kanan)
```

Ini menghasilkan sistem tridiagonal untuk titik-titik interior yang diselesaikan dengan `numpy.linalg.solve`. Distribusi konsentrasi akhir dicetak ke terminal dan divisualisasikan sebagai grafik yang disimpan sebagai `soal_11_27_plot.png`.

---

## Soal 11.28 — Sistem Pentadiagonal

**Permasalahan:**
Selesaikan sistem persamaan dengan matriks pentadiagonal (bandwidth = 5) berikut:

```
[ 8  -2   2   0   0] [x1]   [5]
[-2   9  -4  -1   0] [x2]   [2]
[-1  -3   7  -1  -2] [x3] = [0]
[ 0  -4  -2  12  -5] [x4]   [1]
[ 0   0  -7  -3  15] [x5]   [5]
```

**Cara Pengerjaan:**

Matriks pentadiagonal memiliki **bandwidth 5** — setiap baris memiliki paling banyak 5 elemen tak-nol (2 di kiri diagonal, 1 diagonal, 2 di kanan diagonal).

Fungsi `pentadiagonal_solve(A, b)` mengimplementasikan eliminasi Gaussian yang dimodifikasi untuk matriks berpita:

1. **Forward Elimination:** Untuk setiap baris `i`, normalisasi baris dengan membagi oleh pivot, lalu eliminasi elemen di bawahnya hanya sampai batas bandwidth (baris `i+1` dan `i+2`):
   ```python
   for j in range(i+1, min(i+3, n)):   # hanya 2 baris di bawah
       factor = Ab[j, i]
       Ab[j] -= factor * Ab[i]
   ```

2. **Backward Substitution:** Rekonstruksi solusi dari belakang, juga terbatas pada bandwidth.

Hasil diverifikasi dengan `numpy.linalg.solve` menggunakan matriks penuh. Pendekatan berpita ini jauh lebih efisien dari eliminasi Gauss standar untuk matriks yang sebagian besar berisi nol.
