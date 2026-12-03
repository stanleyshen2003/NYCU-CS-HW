# NNIE Homework 2 - 網際網路工程實務

**Deadline**: 2026/05/18 23:59
**Submission Format**: PDF to E3
**Course**: 網際網路工程實務 (Internet Engineering Practice)

---

## 📌 Assignment Objectives

本次作業目的為讓同學熟悉路由公開資訊的蒐集與分析。請自行尋找各種資源測試與觀察路由。

**Important Notes**:
- 作業的題目不一定可以有 100% 確定的結論
- 請根據你所觀察到的現象進行推論，寫下你的想法，並附上證據
- 越詳細越好。若真的找不到明確的證據，也可以盡量寫下你的推論

---

## 🔗 Available Resources

You may use these resources, or find others:

- 系上工作站 (Department Workstations)
- https://bgp.tools/
- https://bgp.he.net/
- https://stat.ripe.net/
- https://atlas.ripe.net/

---

## ❓ Question 1: Neighboring ASNs of AS9916 (25%)

**Task**:
嘗試找出盡可能多與 AS9916 相鄰的 ASN，對於每個有相鄰的 ASN 請寫出你如何發現的，並附上證據證明其與 AS9916 相鄰。

**Requirements**:
- Find as many neighboring ASNs as possible
- For each neighboring ASN:
  - Explain **how** you discovered it
  - Provide **evidence** proving the adjacency
  - Reference specific looking glass or BGP data

**Tips**:
- Use BGP looking glass services to query AS9916 routes
- Check BGP dumps and historical data
- Look at peering relationships in BGP databases

---

## ❓ Question 2: Server Location Inference (15%)

**Target IP**: `142.251.157.119`

**Task**:
從至少 3 個國家觀察 142.251.157.119 的 RTT 與路由，嘗試推測 142.251.157.119 的伺服器實體位於哪個國家。

**Requirements**:
- Observe RTT and routing from **at least 3 different countries**
- Analyze the observed data
- Infer the **physical location** of the server
- Provide reasoning based on RTT patterns and AS paths

**Hints**:
- Use RIPE ATLAS for geographically distributed probes
- Cross-reference AS paths with known data center locations
- Consider RTT trends (lower RTT typically indicates closer proximity)

---

## ❓ Question 3: High RTT Analysis (40%)

**Source AS**: AS149791
**Destination IP**: 140.112.172.4
**Observed RTT**: ~150ms
**Problem**: Very high latency for what should be a regional connection

### Traceroute Result (Provided in PDF)

```
My traceroute [v0.95]
S:3389156 (103.186.118.254) -> d.t.cc (140.112.172.4)
Packets: Sent = 30, Received = 30, Lost = 0 (0%), min = 0.7ms, max = 167.3ms

Hop | IP Address        | Hostname                          | ASN   | RTT (ms)
----|-------------------|-----------------------------------|-------|----------
1   | 172.18.0.1        | -                                 | -     | 0.07
2   | 10.88.15.252      | -                                 | -     | 0.10
3   | 140.112.16.190    | -                                 | 17716 | 11.76
4   | 140.112.149.121   | -                                 | 17716 | 0.80
... (full trace in PDF)
```

### Sub-questions:

#### 3a. Physical Location of 103.186.118.22 (6%)

**Task**: 103.186.118.22 主機的物理位置在哪裡?

- Identify the physical location of IP 103.186.118.22
- Use WHOIS, GeoIP, or reverse DNS lookups
- Consider the context of the AS it belongs to

#### 3b. AS and Location of 203.163.222.116 (7%)

**Task**: 第 2 跳 203.163.222.116 實際上是哪個 AS 的節點? 物理位置在哪裡?

- Identify which AS owns the IP 203.163.222.116
- Determine its physical location
- Provide evidence from BGP databases or WHOIS

#### 3c. Packet Loss Analysis (5%)

**Task**: 為何第 3,4 跳的 packet loss 這麼高，後面的 packet loss 仍然可以是 0% ?

- Explain why hops 3 and 4 have high packet loss
- Why does packet loss recover to 0% at later hops?
- Consider: ICMP rate limiting, path changes, routing policies

#### 3d. End-to-End Path Analysis (5%)

**Task**: 找公開的 traceroute 服務，嘗試分析 103.186.118.22 -> 140.112.172.4 的去程與回程分別經過哪些 AS 與國家 (經過的 router 的物理位置)

- Find public traceroute services (e.g., looking glass, RIPE Atlas)
- Trace the **forward path** (103.186.118.22 → 140.112.172.4):
  - List all ASNs traversed
  - List countries for each hop
- Trace the **return path** (140.112.172.4 → 103.186.118.22):
  - List all ASNs traversed
  - List countries for each hop
- Note any asymmetries

#### 3e. Optimal Path Design (7%)

**Task**: 你覺得 103.186.118.22 -> 140.112.172.4 最近的路由應該是如何走? (寫出經過哪些 AS)

- Design an **optimal routing path** based on:
  - Geography (source and destination locations)
  - AS topology
  - Known peering points
- List the ASNs that should ideally be traversed
- Justify your design

#### 3f. Detour/Inefficiency Analysis (10%)

**Task**: 根據 d 與 e 結果，檢視去程與回程是否發生了繞路的問題，嘗試分析造成繞路的原因

- Compare actual path (from 3d) with optimal path (from 3e)
- Identify any **detours** (inefficient routing)
- Analyze possible causes:
  - BGP policies (export/import policies)
  - Peering issues
  - Lack of direct interconnection
  - Geographic constraints
  - Traffic engineering

---

## ❓ Question 4: Routing Delay Comparison (20%)

**Source AS**: AS17716
**Target IPs**:
- 103.147.22.36
- 103.147.22.128
- 103.186.118.22

**Observation**: Although the three targets have similar routing paths, their latencies differ significantly.

### Provided Data (Traceroute Results in PDF)

Three tables showing traceroute results from AS17716 to each IP, with varying RTT values.

### Sub-questions:

#### 4a. Why is 103.147.22.36 Low-Latency? (6%)

**Task**: 103.147.22.36 延遲較低的原因？

- Identify factors contributing to **lower latency**
- Consider:
  - Physical proximity
  - Direct peering
  - Fewer hops
  - Lower hop latencies
- Provide evidence from routing data

#### 4b. Latency Difference Between Similar IPs (8%)

**Task**: 103.147.22.128 與 103.147.22.36 同一段，但延遲不同的原因？

- Both IPs are in the 103.147.22.0/24 subnet
- Yet they have different latencies
- Possible causes:
  - Different routing policies
  - Different peering points
  - Load balancing asymmetry
  - Anycast variations
- Analyze with public traceroute data

#### 4c. Routing vs. Latency Disparity (6%)

**Task**: 103.186.118.22 與 103.147.22.0/24 使用同樣廣播策略，延遲有顯著差異，原因爲何？

- Both use the **same broadcast/advertise strategy**
- Yet 103.186.118.22 has significantly different latency
- Investigate:
  - Actual physical location differences
  - Different data centers
  - Different peering arrangements
  - BGP route manipulation

---

## 📊 Grading Rubric

| Question | Points | Criteria |
|----------|--------|----------|
| 1 | 25% | Number of ASNs found, evidence quality, discovery methodology |
| 2 | 15% | Observations from 3+ countries, reasoning quality, location accuracy |
| 3a | 6% | Accuracy of location identification |
| 3b | 7% | AS identification, location accuracy |
| 3c | 5% | Understanding of packet loss behavior |
| 3d | 5% | Complete path analysis (forward & return), country identification |
| 3e | 7% | Quality of path design, logical justification |
| 3f | 10% | Detour identification, root cause analysis |
| 4a | 6% | Analysis quality, evidence |
| 4b | 8% | Understanding of similar-subnet routing |
| 4c | 6% | Analysis of broadcast strategy impact |

**Total**: 100%

---

## 💡 Tips for Success

### Evidence Quality
- Screenshots of looking glass queries
- Actual traceroute outputs
- BGP AS-path dumps
- WHOIS information
- GeoIP location data

### Tools & Techniques
- **Traceroute**: `traceroute`, public traceroute services
- **BGP Queries**: looking glass, route servers
- **Geolocation**: MaxMind, IP2Location, GeoIP databases
- **AS Information**: WHOIS, AS descriptions
- **Network Information**: RIPE STAT, RIPE ATLAS

### Writing Tips
- Be specific and detailed
- Always cite your sources
- Include timestamps for time-sensitive data
- Use tables to organize complex information
- Explain your reasoning, not just conclusions

---

## 📤 Submission

- **Format**: PDF file
- **Destination**: E3 (課程管理系統)
- **Deadline**: 2026/05/18 23:59
- **Content**: Include all analysis, evidence, and reasoning for each question

---

## 🔍 Reference Information

### Key IP Addresses
- **142.251.157.119**: Target for geolocation inference
- **140.112.172.4**: Destination for RTT analysis
- **103.186.118.22**: Source for path analysis
- **203.163.222.116**: Hop 2 in question 3

### Key AS Numbers
- **AS9916**: Neighbor discovery target
- **AS149791**: Source for question 3
- **AS17716**: Source for question 4
- **AS9605, AS7539, 18041**: Mentioned in provided traceroute

---

**Good luck! 加油！** 🚀
