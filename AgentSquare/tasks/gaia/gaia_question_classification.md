# GAIA 数据集题目分类

基于题目特征将 GAIA validation 集（165题）分为以下类型：

## 分类概览

| 主类型 | 子类型 | 题目数 | 说明 |
|--------|--------|--------|------|
| **Text** | Text-Math | 43 | 需要数学计算 |
| | Text-MultiHop | 43 | 多跳推理，需链接多个信息源 |
| | Text-General | 24 | 一般性问答 |
| | Text-Factual | 6 | 简单事实查询 |
| | Text-WebSearch | 14 | 明确需要网络搜索 |
| **File** | File-Spreadsheet | 14 | Excel/CSV 表格处理 |
| | File-PDF | 3 | PDF 文档分析 |
| | File-Document | 3 | Word/PPT/TXT 文档 |
| | File-Code | 5 | Python/JSON/PDB 等代码文件 |
| **MM** | MM-Image | 10 | 图片理解 |
| | MM-Audio | 3 | 音频处理 |

---

## Level 1 (53题)

### Text-Math (14题)
`[4, 6, 9, 16, 18, 40, 78, 86, 122, 123, 133, 136, 138, 154]`

### Text-MultiHop (8题)
`[19, 22, 50, 57, 112, 128, 156, 158]`

### Text-General (11题)
`[34, 39, 59, 61, 87, 99, 110, 116, 124, 130, 153]`

### Text-Factual (2题)
`[96, 134]`

### Text-WebSearch (7题)
`[41, 43, 52, 58, 146, 150, 152]`

### File-Spreadsheet (3题)
`[36, 94, 157]`

### File-Document (3题)
`[28, 77, 83]`

### File-Code (1题)
`[119]`

### MM-Image (2题)
`[55, 66]`

### MM-Audio (2题)
`[105, 143]`

---

## Level 2 (86题)

### Text-Math (21题)
`[2, 7, 15, 32, 35, 45, 51, 56, 60, 63, 70, 76, 80, 101, 111, 114, 139, 147, 151, 162, 163]`

### Text-MultiHop (27题)
`[0, 1, 13, 14, 23, 26, 29, 42, 44, 49, 54, 67, 71, 73, 81, 82, 85, 93, 102, 113, 117, 118, 121, 125, 129, 141, 144]`

### Text-General (10题)
`[8, 46, 89, 97, 98, 127, 137, 149, 161, 164]`

### Text-Factual (2题)
`[3, 135]`

### Text-WebSearch (6题)
`[12, 25, 30, 33, 38, 120]`

### File-Spreadsheet (7题)
`[5, 53, 88, 92, 115, 140, 142]`

### File-PDF (3题)
`[64, 74, 108]`

### File-Code (2题)
`[11, 48]`

### MM-Image (7题)
`[20, 72, 90, 103, 106, 107, 148]`

### MM-Audio (1题)
`[47]`

---

## Level 3 (26题)

### Text-Math (8题)
`[10, 27, 62, 91, 100, 109, 155, 160]`

### Text-MultiHop (8题)
`[21, 24, 31, 65, 95, 104, 145, 159]`

### Text-Factual (2题)
`[68, 69]`

### Text-WebSearch (1题)
`[131]`

### File-Spreadsheet (4题)
`[75, 79, 84, 126]`

### File-Code (2题)
`[17, 37]`

### MM-Image (1题)
`[132]`

---

## 按类型搜索建议

针对不同题型可能需要不同的模块配置：

| 类型 | 推荐 Planning | 推荐 Reasoning | 推荐 ToolUse | 推荐 Memory |
|------|--------------|----------------|--------------|-------------|
| Text-Math | IO/GAIA | COT | None | None |
| Text-MultiHop | GAIA | ReAct/COT | Selection | DILU |
| Text-WebSearch | IO | ReAct | Selection | None |
| File-Spreadsheet | IO | COT | Selection | None |
| File-PDF | GAIA | COT | Selection | None |
| MM-Image | GAIA | COT | Selection | None |
| MM-Audio | GAIA | COT | Selection | None |

---

## JSON 格式（供代码使用）

```json
{
  "Level1": {
    "Text-Math": [4, 6, 9, 16, 18, 40, 78, 86, 122, 123, 133, 136, 138, 154],
    "Text-MultiHop": [19, 22, 50, 57, 112, 128, 156, 158],
    "Text-General": [34, 39, 59, 61, 87, 99, 110, 116, 124, 130, 153],
    "Text-Factual": [96, 134],
    "Text-WebSearch": [41, 43, 52, 58, 146, 150, 152],
    "File-Spreadsheet": [36, 94, 157],
    "File-Document": [28, 77, 83],
    "File-Code": [119],
    "MM-Image": [55, 66],
    "MM-Audio": [105, 143]
  },
  "Level2": {
    "Text-Math": [2, 7, 15, 32, 35, 45, 51, 56, 60, 63, 70, 76, 80, 101, 111, 114, 139, 147, 151, 162, 163],
    "Text-MultiHop": [0, 1, 13, 14, 23, 26, 29, 42, 44, 49, 54, 67, 71, 73, 81, 82, 85, 93, 102, 113, 117, 118, 121, 125, 129, 141, 144],
    "Text-General": [8, 46, 89, 97, 98, 127, 137, 149, 161, 164],
    "Text-Factual": [3, 135],
    "Text-WebSearch": [12, 25, 30, 33, 38, 120],
    "File-Spreadsheet": [5, 53, 88, 92, 115, 140, 142],
    "File-PDF": [64, 74, 108],
    "File-Code": [11, 48],
    "MM-Image": [20, 72, 90, 103, 106, 107, 148],
    "MM-Audio": [47]
  },
  "Level3": {
    "Text-Math": [10, 27, 62, 91, 100, 109, 155, 160],
    "Text-MultiHop": [21, 24, 31, 65, 95, 104, 145, 159],
    "Text-Factual": [68, 69],
    "Text-WebSearch": [131],
    "File-Spreadsheet": [75, 79, 84, 126],
    "File-Code": [17, 37],
    "MM-Image": [132]
  }
}
```
