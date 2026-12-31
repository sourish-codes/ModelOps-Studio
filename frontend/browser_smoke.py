"""Optional browser acceptance test for an isolated, running ModelOps Studio server.

Install Playwright in a separate testing environment and provide browser executable
(optional MODELOPS_CHROME) plus a generated test admin token (MODELOPS_TEST_TOKEN).
Never use this script against an existing workspace containing real model data.
"""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

URL = os.environ.get("MODELOPS_TEST_URL", "http://127.0.0.1:8010")
TOKEN = os.environ["MODELOPS_TEST_TOKEN"]
OUT = Path(os.environ.get("MODELOPS_SCREENSHOTS", "browser-smoke-output"))
OUT.mkdir(parents=True, exist_ok=True)
PAGES = [
    "Overview", "Datasets", "Training Lab", "Experiments", "Evaluation Lab",
    "Model Registry", "Deployments", "Prediction Playground", "Monitoring",
    "Drift Lab", "Pipelines", "Governance", "Documentation", "Settings",
]
errors = []
with sync_playwright() as pw:
    launch = {"headless": True}
    if os.environ.get("MODELOPS_CHROME"):
        launch.update(executable_path=os.environ["MODELOPS_CHROME"], args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage", "--single-process"])
    browser = pw.chromium.launch(**launch)
    page = browser.new_page(viewport={"width": 1440, "height": 1000}, device_scale_factor=1)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(URL, wait_until="networkidle")
    page.get_by_role("heading", name="From experiment to reliable intelligence.").wait_for()
    # Desktop header centering and six current lifecycle stage colors.
    assert page.locator(".header .nav").evaluate(
        "(n) => Math.abs((n.getBoundingClientRect().left+n.getBoundingClientRect().right)/2"
        "-(n.closest('.header').getBoundingClientRect().left+n.closest('.header').getBoundingClientRect().right)/2) <= 1"
    )
    stage_colors = page.locator(".home #lifecycle .architecture > div").evaluate_all(
        "(items) => items.map(item => getComputedStyle(item).backgroundColor)"
    )
    assert len(stage_colors) == 6 and len(set(stage_colors)) == 6
    page.screenshot(path=OUT / "home.png", full_page=True)
    page.goto(URL + "/#token=" + TOKEN)
    page.reload()
    page.get_by_role("heading", name="Overview", exact=True).wait_for()
    page.get_by_text("Dataset versions", exact=True).wait_for()
    assert "token=" not in page.url
    page.screenshot(path=OUT / "overview.png", full_page=True)
    for route in PAGES:
        page.locator(".sidebar").get_by_role("button", name=route, exact=True).click()
        page.get_by_role("heading", name=route, exact=True).wait_for()
    page.locator(".sidebar").get_by_role("button", name="Datasets", exact=True).click()
    page.get_by_role("button", name="Generate dataset").click()
    page.get_by_text("Dataset inspection", exact=True).wait_for(timeout=30000)
    page.get_by_text("SHA-256 CHECKSUM", exact=True).wait_for()
    page.locator(".sidebar").get_by_role("button", name="Training Lab", exact=True).click()
    page.get_by_label("Dataset version", exact=True).select_option(index=1)
    page.get_by_label("Model name", exact=True).fill("Browser acceptance classifier")
    page.get_by_role("button", name="Start training", exact=True).click()
    page.get_by_role("button", name="Evaluate candidate ↗", exact=True).wait_for(timeout=120000)
    page.get_by_role("button", name="Evaluate candidate ↗", exact=True).click()
    page.get_by_label("Model version", exact=True).select_option(index=1)
    page.get_by_label("Minimum held-out F1", exact=True).fill("0")
    page.get_by_role("button", name="Evaluate quality gate", exact=True).click()
    page.get_by_text("Quality gate evaluated", exact=True).wait_for(timeout=30000)
    page.get_by_role("button", name="Review registry ↗", exact=True).click()
    page.get_by_label("Version", exact=True).select_option(index=1)
    page.get_by_label("Decision reason", exact=True).fill("Isolated browser acceptance test")
    page.get_by_role("button", name="Approve candidate", exact=True).click()
    page.get_by_text("Model approved", exact=True).wait_for(timeout=30000)
    page.locator(".sidebar").get_by_role("button", name="Deployments", exact=True).click()
    page.get_by_label("Approved version", exact=True).select_option(index=1)
    page.get_by_label("Release reason", exact=True).fill("Isolated browser acceptance test")
    page.get_by_role("button", name="Deploy model", exact=True).click()
    page.get_by_text("Deployment request completed", exact=True).wait_for(timeout=30000)
    page.get_by_role("button", name="Prediction playground ↗", exact=True).click()
    page.get_by_role("button", name="Use dataset preview row", exact=True).click()
    page.wait_for_function("Array.from(document.querySelectorAll('form input[required]')).every(el => el.value !== '')")
    page.get_by_role("button", name="Run real prediction", exact=True).click()
    page.get_by_text("Prediction measured", exact=True).wait_for(timeout=30000)
    page.get_by_text("PREDICTION", exact=True).wait_for()
    page.screenshot(path=OUT / "prediction.png", full_page=True)
    page.locator(".sidebar").get_by_role("button", name="Monitoring", exact=True).click()
    page.get_by_role("heading", name="Monitoring", exact=True).wait_for()
    chart = page.locator(".prediction-chart")
    assert chart.get_attribute("data-chart-mode") == "example"
    assert "not live telemetry" in chart.inner_text()
    chart.get_by_role("button", name="Live", exact=True).click()
    assert chart.get_attribute("data-chart-mode") == "live"
    counts = chart.locator("[data-request-count]").evaluate_all(
        "(items) => items.map(item => Number(item.dataset.requestCount))"
    )
    assert len(counts) >= 2 and sum(counts) == 1
    assert chart.locator(".prediction-fill").count() == 1
    chart.get_by_role("button", name="Example", exact=True).click()
    assert chart.locator("[data-request-count]").count() == 0
    page.screenshot(path=OUT / "monitoring.png", full_page=True)
    page.locator(".sidebar").get_by_role("button", name="Drift Lab", exact=True).click()
    page.get_by_role("button", name="Check statistical drift", exact=True).click()
    page.get_by_text("Statistical drift analysis completed", exact=True).wait_for(timeout=30000)
    mobile = browser.new_page(viewport={"width":390,"height":844}, is_mobile=True, has_touch=True)
    mobile.goto(URL + "/#token=" + TOKEN)
    mobile.get_by_role("heading", name="Overview", exact=True).wait_for()
    mobile.get_by_role("button", name="Toggle navigation").click()
    mobile.locator(".sidebar").get_by_role("button", name="Datasets", exact=True).click()
    mobile.get_by_role("heading", name="Datasets", exact=True).wait_for()
    assert not errors, errors
    mobile.screenshot(path=OUT / "mobile.png", full_page=True)
    browser.close()
    print(json.dumps({"routes": 15, "dataset": "generated", "training": "completed",
                      "gate": "passed", "approval": "recorded", "deployment": "active",
                      "prediction": "measured", "drift": "recorded", "mobile": "passed",
                      "browser_errors": len(errors)}))
