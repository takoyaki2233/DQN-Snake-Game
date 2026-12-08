# Snake 專案指示

## 檔案分工

- `game.py` 提供共用的 Gymnasium `SnakeGame`、遊戲規則、預設獎勵和原始觀測。
- `play.py` 負責 Pygame 渲染與人工遊玩。`plot.py` 負責讀取逐局分數 CSV 並繪圖。
- `dqn.py` 使用 Stable-Baselines3 的 DQN。`q-learn.py` 實作表格型 Q-Learning。兩者各自使用 `SnakeGame`。
- 新增或調整演算法時，將實作、參數與觀測編碼放到該演算法的單一檔案，沿用共用介面。若現有介面缺少必要資料，先向使用者說明缺口並討論再改共用程式。

## 訓練與觀測

- 獎勵權重、超參數、種子與訓練步數由各演算法檔管理。以 `SnakeGame(rewards=...)` 覆蓋所需的獎勵項目。
- 透過 `reset()` 和 `step()` 取得 `obs`，由各演算法自行擷取及編碼所需特徵。`obs` 提供 `snake`、`food`、`direction`、`steps_since_food`，欄位格式見 [README.md](README.md#觀察資料)。
- DQN 如需改變輸入格式，在 `dqn.py` 內使用 Gymnasium 觀測 wrapper，並宣告對應的 `observation_space`。Q-Learning 在 `q-learn.py` 內將所選特徵編成可雜湊的 Q-table 鍵。訓練與回放使用同一套編碼。
- `terminated` 表示死亡或勝利，`truncated` 表示逾時。任一旗標成立時，在下一步前呼叫 `reset()`。

## 逐局分數與繪圖

- 每個完成的訓練回合記錄 `episode,training_steps,score`，其中 `training_steps` 為該局結束時的累計環境步數，`score` 取自 `info["score"]`。
- DQN 輸出 `DQN_episodes.csv`，Q-Learning 輸出 `QL_episodes.csv`。`python plot.py` 自動讀取目前資料夾中已有的資料並疊圖。各演算法可獨立調整超參數和訓練步數。
