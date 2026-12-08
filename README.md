# Snake 共用環境

`game.py` 提供遊戲環境，`play.py` 提供 Pygame 渲染與人工遊玩。
QL、DQN 各自負責觀察編碼、選動作、學習與模型存讀。
目前沒有實作訓練演算法或模型檔案格式，也沒有新增第三方環境框架依賴。

## 接口

```python
from game import SnakeGame, STRAIGHT, TURN_RIGHT, TURN_LEFT

env = SnakeGame(
    width=5, height=5,
    render_mode=None,       # None：靜默；"human"：顯示
    fps=15,                 # 只在顯示時限制速度
    time_out=None,          # 連續未吃食物步數上限；None：關閉
    rewards={"food": 10},   # 只覆寫指定項目
)
obs, info = env.reset(seed=42)
obs, reward, game_over, is_timed_out, info = env.step(STRAIGHT)
keep_running = env.render()  # 關窗或 Esc 回傳 False；靜默時永遠 True
env.close()                  # 可重複呼叫；實際使用請放在 finally
```

- 動作為整數：`0` 直走、`1` 右轉、`2` 左轉；方向以畫面座標計算。
- 配置與動作由呼叫端確保型別及數值有效，環境不額外檢查。
- 呼叫端依 `game_over` / `is_timed_out` 停止本局，並在下一局前呼叫 `reset()`；環境不檢查終局後的呼叫。
- `game_over` 表示死亡或填滿棋盤；`is_timed_out` 表示 time_out。
- `info` 包含 `score`、`ate_food`、`reason`；reason 為 `None / "death" / "win" / "time_out"`。
- 填滿棋盤優先於 time_out；吃食物會歸零未吃食物計數。1×1 棋盤在 reset 時已填滿。
- 預設獎勵：`move=-0.01`、`food=10`、`death=-10`、`win=20`。每步只給其中一項；time_out 當步給 move 獎勵。
- `reset(seed=...)` 重現食物隨機序列；`reset()` 延續現有隨機序列。固定種子搭配相同動作序列才能重現同一局。

## 觀察資料

`obs` 是新的 dict，所有值均為不可變資料，不會隨後續 step/reset 改變：

| 欄位 | 內容 |
| --- | --- |
| `snake` | `((x, y), ...)`，完整蛇身，依頭到尾排列 |
| `direction` | `(dx, dy)`，目前方向 |
| `food` | `(x, y)`；填滿時為 `None` |
| `width`, `height` | 棋盤大小 |
| `steps` | 本局已執行步數，包含致死的一步 |
| `steps_since_food` | 連續未吃食物步數 |
| `time_out` | 步數上限或 `None` |
| `game_over`, `is_timed_out` | 本局結束旗標 |

包含完整可觀察遊戲局面與 time_out 所需計數，不包含隨機產生器的內部狀態。
QL 可編碼為 tuple；DQN 可編碼為棋盤通道或特徵向量。環境不先刪減資訊。
不要直接修改 `env.snake` 等內部狀態，算法應從 obs 取資料、透過 step 推進。

## 訓練與展示如何呼叫

未來的算法入口用 `argparse` 的 `--render`（`action="store_true"`）取得布林值，傳給環境：

```python
env = SnakeGame(render_mode="human" if args.render else None,
                time_out=args.time_out)
```

同一個執行迴圈可用於訓練與已載入模型的展示：

```python
def run_episode(agent, *, training=False, render=False, time_out=None, seed=None):
    env = SnakeGame(render_mode="human" if render else None, time_out=time_out)
    try:
        obs, info = env.reset(seed=seed)
        if not env.render():
            return False  # 外層也應停止後續局數
        while not (env.game_over or env.is_timed_out):
            action = agent.act(obs, explore=training)
            next_obs, reward, game_over, is_timed_out, info = env.step(action)
            if training:
                # 此處由 QL / DQN 各自更新；保留兩種結束旗標。
                # game_over 不估計下一狀態價值；time_out 一般仍可估計。
                pass
            obs = next_obs
            if not env.render():
                return False
        return True
    finally:
        env.close()
```

`agent.act` 僅為呼叫示意，不是目前提供的類別。展示前由算法自己的程式載入模型，
使用 `training=False, render=True`，關閉探索與學習。
關窗不會呼叫 step、不會新增死亡或截斷資料；呼叫端收到 False 後應退出整次執行。
渲染處理完當前一步才會檢查關窗事件，已完成的合法轉移仍可學習。

## 人工遊玩與驗證

靜默環境只需要 Python 標準函式庫。顯示與人工遊玩另需 Pygame：

```bash
python3 -m pip install pygame
python3 play.py
python3 -m unittest -v
```

人工模式方向鍵走一步，反方向忽略；R 重開，Esc 或關窗退出。
AI 渲染不接收方向鍵或 R，避免干擾訓練。

無實際螢幕的渲染測試可用：

```bash
SDL_VIDEODRIVER=dummy python3 -m unittest -v
```

未安裝 Pygame 時只有渲染測試會跳過。Pygame 顯示視窗為單一共用資源，
目前只支援同一時間顯示一個環境；可以同時建立多個靜默環境。

## 評估平均分數曲線

`plot.py` 共用於 QL、DQN。每個訓練實驗輸出一份 CSV，每次評估寫一列：

```csv
training_steps,mean_score
10000,2.5
20000,4.0
30000,5.2
```

`training_steps` 為累計訓練步數，不含評估步數；`mean_score` 為該次評估平均吃到的食物數。
例如每訓練 10,000 步，關閉探索與學習，以相同的 20 個評估種子跑完後取平均。
CSV 依訓練步數遞增寫入；平均值由各自訓練程式計算，繪圖程式不額外平滑或聚合。
公平比較需使用相同棋盤、獎勵、`time_out` 與評估種子。

```bash
python3 -m pip install matplotlib

# 單一曲線，預設輸出 learning_curve.png
python3 plot.py QL.csv

# 多條曲線疊圖，指定輸出位置
python3 plot.py QL.csv DQN.csv -o comparison.png
```

圖例使用 CSV 檔名（不含副檔名）；輸出資料夾須已存在，同名圖片會覆寫。
程式直接輸出圖檔，不開視窗，也不依賴 Pygame。
