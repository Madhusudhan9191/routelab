from playwright.sync_api import sync_playwright
from pathlib import Path
with sync_playwright() as p:
    b=p.chromium.launch(channel="chrome",headless=True)
    page=b.new_page()
    page.route("http://localhost:8770/**",lambda r:r.fulfill(path=Path({"":"index.html","metrics":"metrics.json","compare":"sample.json"}[r.request.url.split("/")[-1]]).resolve()))
    page.goto("http://localhost:8770/")
    page.click("button[type=submit]")
    page.wait_for_selector(".winner",timeout=5000)
    assert page.locator("article strong").all_text_contents()==["Returns","Billing","Billing"]
    for width in [1280,390]:
        page.set_viewport_size(dict(width=width,height=850))
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
    page.click("button:text('Account')")
    assert not page.locator(".winner").count()
    print("PASS")
    b.close()
