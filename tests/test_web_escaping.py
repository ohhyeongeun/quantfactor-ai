"""업로드한 CSV의 글자가 화면에서 HTML로 실행되지 않는지 확인한다."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from quantfactor.web.app import app

APP_JS = Path(__file__).parents[1] / "src/quantfactor/web/static/app.js"
PAYLOAD = "<img src=x onerror=alert(1)>"

# 브라우저 없이 app.js를 불러 표를 그리고, 화면에 넣은 HTML을 돌려준다.
HARNESS = """
const fs = require("fs"), vm = require("vm");
const {backtest, screen} = JSON.parse(fs.readFileSync(0, "utf8"));
const nodes = {};
const node = (id) => (nodes[id] ??= {innerHTML: "", textContent: "", value: "", options: [1, 2], appendChild() {}});
const ctx = {
  console, Number, window: {addEventListener() {}},
  document: {getElementById: node, querySelector: node, querySelectorAll: () => [], createElement: () => ({})},
  Chart: class { destroy() {} },
  fetch: async () => ({ok: true, json: async () => screen}),
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), ctx);
ctx.renderBacktest(backtest);
ctx.runScreen().then(() => console.log(JSON.stringify(
  ["#table-holdings tbody", "#table-screener tbody"].map((id) => nodes[id].innerHTML))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js가 필요합니다")
def test_uploaded_csv_text_is_escaped_in_tables():
    # 재무 열이 없으면 스크리너가 KeyError로 멈추므로 함께 넣는다.
    extra = "roe,net_margin,asset_turnover,roa,debt_to_equity"
    rows = [f"date,ticker,name,sector,close,{extra}"]
    for month in range(1, 37):
        date = f"{2020 + (month - 1) // 12}-{(month - 1) % 12 + 1:02d}-28"
        for i in range(12):
            price = 100 + month * (i % 5 + 1) * 0.3 + (month * (i + 3)) % 7
            rows.append(f"{date},T{i}{PAYLOAD},N{PAYLOAD},S{i % 3}{PAYLOAD},{price},0.1,0.1,1,0.05,0.5")

    client = TestClient(app)
    try:
        upload = client.post("/api/upload-csv", files={"file": ("x.csv", "\n".join(rows).encode())})
        assert upload.status_code == 200, upload.text
        backtest = client.post("/api/backtest", json={"selected_factors": ["momentum", "volatility"]})
        screen = client.post("/api/screen", json={"factor_weights": {"momentum": 1}, "top_n": 5})
        assert backtest.status_code == 200, backtest.text
        assert screen.status_code == 200, screen.text
    finally:
        client.post("/api/reset-dataset")

    out = subprocess.run(
        ["node", "-e", HARNESS, str(APP_JS)],
        input=json.dumps({"backtest": backtest.json(), "screen": screen.json()}),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert out.returncode == 0, out.stderr
    for html in json.loads(out.stdout):
        assert "&#60;img src=x onerror=alert(1)&#62;" in html
        assert "<img" not in html
