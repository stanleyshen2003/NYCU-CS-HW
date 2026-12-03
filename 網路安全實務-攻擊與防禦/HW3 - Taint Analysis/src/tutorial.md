# 污點分析入門教學（完全新手版）

## 先說：這在幹嘛？

想像你是一個保全，你的工作是：

> 「追蹤這個可疑包裹，從入口（source）一路追到倉庫（sink），看看它有沒有被動過手腳。」

**污點分析（Taint Analysis）** 就是幫程式做這件事：
- 把「使用者輸入」當成可疑包裹（打上污點 taint）
- 追蹤這包東西在程式裡怎麼流動
- 最後看它有沒有流到危險的地方（像是輸出、執行指令、存資料庫等）

---

## 為什麼需要這個？

很多安全漏洞的根本原因是：

```
使用者輸入的壞資料 → 沒被過濾 → 跑進了危險的地方
```

例如：
- SQL Injection：輸入的字串直接跑進了 SQL 查詢
- Buffer Overflow：輸入太長的字串直接跑進了固定大小的記憶體

污點分析可以自動找出這些路徑，告訴你「這個輸入有沒有可能跑到危險的地方」。

---

## 這次的程式在幹嘛？

### 目標程式（vuln.c）

```
[使用者輸入]  →  [XOR 運算]  →  [複製到輸出]
 user_input       process_data()    copy_to_output()
 (Source)                           output_buf (Sink)
```

用 C 寫的一個簡單程式：
1. 有一個全域變數 `user_input`，裡面預先填了 "AAAAAAAAAAAAAAAA"（16 個 A）
2. 把每個字元 XOR 0x42（一種簡單的資料轉換）
3. 用 `strncpy` 把結果複製到 `output_buf`
4. 印出來

**重點：** `user_input` 是外部輸入，`output_buf` 是輸出。我們想知道輸入有沒有流到輸出。

---

## 什麼是 Triton？

**Triton** 是一個分析工具，可以「模擬執行」一個程式，不是真的跑，而是假裝跑，同時記錄每一步在做什麼。

就像一個超厲害的遊戲模擬器：
- 你給它一個程式（ELF binary）
- 它一行一行模擬執行
- 你可以在任何時候問它「這塊記憶體有污點嗎？」

---

## 三個關鍵概念

### 1. Taint Source（污點來源）
就是你說「這裡的資料是不可信任的」的地方。

```python
ctx.taintMemory(source_addr + i)  # 把這個記憶體位址標記為「有污點」
```

### 2. Taint Propagation（污點傳播）
資料流動的時候，污點也要跟著流。

例如 `a = b`，如果 b 有污點，那 a 也應該有污點。

這次實作的 `hook_strncpy` 就是在做這件事：
```python
if ctx.isMemoryTainted(src + i):   # 來源有污點？
    ctx.taintMemory(dest + i)       # 目標也標污點
else:
    ctx.untaintMemory(dest + i)     # 來源乾淨，目標也乾淨
```

### 3. Taint Sink（污點終點）
你想觀察的「危險位置」。

```python
if ctx.isMemoryTainted(sink_addr + i):
    print("[TAINTED]")  # 危險！污點資料跑到這裡了
else:
    print("[CLEAN]")    # 安全，這裡沒有污點
```

---

## 為什麼要用 Python hook？

Triton 在模擬執行時，會遇到 libc 函數（例如 `memset`、`strncpy`）。

問題是：Triton 是「模擬器」，它不能真的呼叫系統的 libc。

所以我們用 Python 自己寫這些函數的「仿製品」（hook），讓 Triton 遇到這些函數時，改成呼叫我們的 Python 版本。

就像：
```
程式想呼叫 strncpy()
↓
Triton 攔截，改呼叫我們的 hook_strncpy()
↓
我們的 hook 手動複製資料，並傳播污點
```

---

## 執行結果解讀

```
  byte[ 0] @ 0x404100: [TAINTED]
  byte[ 1] @ 0x404101: [TAINTED]
  ...
  byte[15] @ 0x40410f: [TAINTED]

Total tainted bytes at sink: 16/16
```

**解讀：** `output_buf` 的所有 16 個 byte 都是 TAINTED。

這代表：使用者輸入的資料，完整流進了輸出緩衝區。如果這是一個真實的漏洞程式，攻擊者就可以控制輸出的內容。

---

## 完整流程圖

```
[vuln.c 原始碼]
      ↓ gcc 編譯
[vuln binary (ELF)]
      ↓ lief 解析
[載入 Triton 虛擬記憶體]
      ↓ 標記 user_input 為 tainted（TODO 2）
[模擬執行開始]
      ↓
[遇到 memset] → hook_memset → 清空記憶體，untaint
      ↓
[遇到 XOR 指令] → Triton 自動傳播污點
      ↓
[遇到 strncpy] → hook_strncpy → 複製資料，手動傳播污點（TODO 1）
      ↓
[模擬執行結束]
      ↓ 掃描 output_buf（TODO 3）
[印出每個 byte 的污點狀態]
```

---

## 怎麼跑這個程式？

### 環境需求
- Python 3.x
- Linux（x86_64）

### 安裝套件
```bash
pip install triton-library lief
```

### 編譯 C 程式
```bash
gcc -o vuln vuln.c -no-pie -fno-stack-protector -fcf-protection=none
```

> 這幾個 flag 的意思：
> - `-no-pie`：讓程式載入在固定位址（方便分析）
> - `-fno-stack-protector`：關掉 stack 保護（讓模擬更簡單）
> - `-fcf-protection=none`：關掉某種特殊安全指令（避免模擬器出錯）

### 執行分析
```bash
python3 taint_analysis.py
```

---

## 常見 Triton API 速查

| API | 用途 |
|-----|------|
| `ctx.taintMemory(addr)` | 把某個記憶體位址標為 tainted |
| `ctx.untaintMemory(addr)` | 把某個記憶體位址標為 clean |
| `ctx.isMemoryTainted(addr)` | 查詢某個位址是否有污點 |
| `ctx.getConcreteMemoryValue(addr)` | 讀取某個位址的值 |
| `ctx.setConcreteMemoryValue(addr, val)` | 寫入某個位址的值 |
| `ctx.getConcreteRegisterValue(reg)` | 讀取暫存器的值 |
| `ctx.setConcreteRegisterValue(reg, val)` | 設定暫存器的值 |
| `ctx.processing(inst)` | 執行一條指令（Triton 自動追蹤副作用） |

> x86_64 函數呼叫慣例：第 1~3 個參數分別在 `rdi`、`rsi`、`rdx`

---

## 小結

| 名詞 | 一句話解釋 |
|------|----------|
| 污點分析 | 追蹤不可信資料在程式中的流向 |
| Source | 資料的起點（使用者輸入） |
| Sink | 資料的終點（輸出、執行等危險位置） |
| Propagation | 資料流到哪，污點就跟到哪 |
| Triton | 模擬執行 + 污點追蹤的分析框架 |
| Hook | 攔截 libc 函數，改用我們自己的 Python 實作 |

污點分析是資安分析、漏洞研究的基礎工具，理解它就是理解「為什麼有些漏洞那麼難防」的第一步。
