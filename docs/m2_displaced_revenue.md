# M2 — cách tính "If we refuse" (doanh thu khách lẻ bị mất)

Giải thích từng bước cho con số **If we refuse** (doanh thu kỳ vọng từ khách lẻ nếu giữ lại các phòng) ở màn Group decision. Code: `hotel-rm-app/models/m2_littlewood.py` (`expected_min_classic`, `run`).

## 1. Câu hỏi

Một group xin **G** phòng trong **n** đêm với giá **p_L**. Nhận hay từ chối?

- **Nhận group:** thu `G × n × p_L`, và khách lẻ chỉ còn `C − G` phòng.
- **Từ chối group:** khách lẻ có đủ `C` phòng.

"If we refuse" = doanh thu kỳ vọng thêm từ khách lẻ khi có `C` phòng thay vì `C − G` phòng:

```
If we refuse = p_H × n × ( E[min(D, C)] − E[min(D, C − G)] )
Δ            = (G × n × p_L) − If we refuse        (Δ ≥ 0  →  nhận group)
Breakeven    = p_H × ( E[min(D, C)] − E[min(D, C − G)] ) / G
```

- `p_H`: giá trung bình khách lẻ (không phải group) của tháng đến.
- `D`: nhu cầu khách lẻ của đêm đến, giả định phân phối chuẩn `D ~ N(μ, σ²)`.
- `E[min(D, x)]`: số phòng khách lẻ bán trung bình khi chỉ có `x` phòng.

Nhu cầu `D` **không đổi** khi nhận group. Chỉ **trần số phòng** đổi từ `C` thành `C − G`.

## 2. Số phòng bán trung bình khi có x phòng

Mỗi đêm bán `min(D, x)` phòng: nếu khách nhiều hơn phòng thì bán đúng `x`, ngược lại bán đúng số khách đến. Chia các đêm thành hai nhóm bằng đường dọc tại `x` trên hình chuông của `D`:

| Nhóm | Điều kiện | Bán | Đóng góp vào trung bình |
|---|---|---|---|
| Đêm đông | `D ≥ x` | đúng `x` phòng | `x × P(D ≥ x)` |
| Đêm vắng | `D < x` | đúng `D` phòng | `P(D < x) × (nhu cầu TB của các đêm vắng)` |

Đổi `x` sang đơn vị σ: `z = (x − μ) / σ`. Gọi `Φ(z)` là xác suất `D < x`, `φ(z)` là mật độ chuẩn tại `z`.

```
Đêm đông : x × (1 − Φ(z))
Đêm vắng : μ × Φ(z) − σ × φ(z)          (= Φ(z) × nhu cầu TB của nhóm vắng)
Tổng     : E[min(D, x)] = x × (1 − Φ(z)) + μ × Φ(z) − σ × φ(z)
```

Công thức này cùng một phép tính với dạng viết gọn trong code:
`E[min(D,x)] = μ − σ × [φ(z) − z × (1 − Φ(z))]`.

## 3. Ví dụ có số: H1, 15/08/2016, 25 phòng, 3 đêm, €100

Đầu vào (từ M1 và warehouse): `μ = 184,36`, `σ = 26,36`, `C = 187`, `G = 25`, `p_H = 177,2284`, `p_L = 100`.

### 3.1. Từ chối group — trần x = 187

| | Giá trị |
|---|---|
| z = (187 − 184,36) / 26,36 | 0,1002 |
| Φ(z) / 1 − Φ(z) | 0,5399 / 0,4601 |
| φ(z) | 0,3969 |
| Đêm đông: 187 × 0,4601 | 86,04 |
| Đêm vắng: 184,36 × 0,5399 − 26,36 × 0,3969 | 89,07 |
| **E[min(D, 187)]** | **175,11** |

### 3.2. Nhận group — trần x = 162 (187 − 25)

| | Giá trị |
|---|---|
| z = (162 − 184,36) / 26,36 | −0,8483 |
| Φ(z) / 1 − Φ(z) | 0,1981 / 0,8019 |
| φ(z) | 0,2784 |
| Đêm đông: 162 × 0,8019 | 129,90 |
| Đêm vắng: 184,36 × 0,1981 − 26,36 × 0,2784 | 29,19 |
| **E[min(D, 162)]** | **159,09** |

Trong 29,19 của nhóm đêm vắng: nhóm này chiếm 19,81% số đêm, và nhu cầu trung bình trong các đêm đó là `29,19 / 0,1981 ≈ 147,3` phòng (thấp hơn trung bình chung 184 vì chỉ lấy nửa trái của hình chuông). Nên `0,1981 × 147,3 ≈ 29,19`.

### 3.3. Ra tiền

```
Số phòng khách lẻ bị mất mỗi đêm = 175,11 − 159,09 = 16,02 phòng
If we refuse = 177,2284 × 16,0186 × 3 ≈ 8.517 €        (dùng số chưa làm tròn)
Group trả    = 25 × 3 × 100          = 7.500 €
Δ            = 7.500 − 8.517         ≈ −1.017 €        →  từ chối
Breakeven    = 177,2284 × 16,0186 / 25 ≈ 113,56 €/phòng/đêm
```

Mất 16,02 phòng thay vì 25 phòng, vì ở những đêm nhu cầu dưới 162 thì 25 phòng đó vốn đã trống.

## 4. Vì sao tháng 1 breakeven ≈ 0 và tháng 8 cao

- **Tháng 1** (`μ ≈ 71`): cả trần 187 lẫn 162 đều rất cao so với nhu cầu, gần như mọi đêm là "đêm vắng" với cả hai trần. Hai giá trị `E[min]` gần bằng nhau, phần mất ≈ 0, breakeven ≈ 0.
- **Tháng 8** (`μ ≈ 184` trên 187 phòng): nhiều đêm là "đêm đông" khi trần là 162, nên phần mất lớn (16 phòng mỗi đêm) và breakeven cao.

## 5. Giả định và hạn chế

- `D` là phân phối chuẩn với `μ` từ M1 (Holt–Winters, nhân tỷ lệ booking không phải group) và `σ` là sai số dự báo gộp từ backtest (dùng không điều chỉnh).
- Dữ liệu bị cắt ở capacity ước lượng (187/226), nên đuôi nhu cầu cao có thể thấp hơn thực tế.
- `μ`, `σ`, `p_H` của đêm đến được dùng cho **mọi đêm** của stay; `Δ` chỉ nhân với `n`.
- Group được coi là ở đủ mọi đêm đã đặt (không hủy).
