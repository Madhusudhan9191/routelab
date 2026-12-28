from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    b=pw.chromium.launch(channel='chrome',headless=True)
    page=b.new_page()
    page.set_default_timeout(120000)
    page.goto('http://127.0.0.1:18771/')
    page.wait_for_selector('article')
    assert page.locator('option').count()==77
    page.select_option('select','11')
    page.click('button.primary')
    page.wait_for_selector('article .line')
    assert page.locator('article .line').count()==15
    print(page.locator('article .line:first-of-type').all_text_contents())
    for w in [1280,390]:
        page.set_viewport_size({'width':w,'height':850})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.click("button:text('Change PIN')")
    assert page.locator('article strong').count()==3
    print('PASS')
    b.close()
