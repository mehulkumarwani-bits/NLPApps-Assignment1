"""
take_screenshots.py - drives the running web app with Playwright (headless
Chrome) and captures the workflow screenshots used in the report.

usage:  python app.py --port 5055 &      then   python scripts/take_screenshots.py 5055
"""
import os
import sys
import time

from playwright.sync_api import sync_playwright

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "screenshots")
PORT = sys.argv[1] if len(sys.argv) > 1 else "5000"
URL = f"http://127.0.0.1:{PORT}/"
CHROME = "/usr/bin/google-chrome" if os.path.exists("/usr/bin/google-chrome") else None


def run(page, text, domain="auto", tau=0.5, click=None, shot=None, extra=None):
    page.fill("#text", text)
    page.select_option("#domain", domain)
    page.eval_on_selector("#tau", f"(e)=>{{e.value={tau};e.dispatchEvent(new Event('input'))}}")
    page.click("#check")
    page.wait_for_function("document.querySelector('#meta').textContent.includes('domain')")
    time.sleep(0.4)
    if click:
        # only flagged tokens are clickable; if the word was not flagged (e.g. "pain" under the
        # software profile after the leakage fix) take the screenshot without a selection
        loc = page.locator(f"#annotated .tok[data-idx]:has-text('{click}')")
        if loc.count():
            loc.first.click()
            time.sleep(0.3)
        else:
            print(f"  note: '{click}' not flagged - no token selected")
    if extra:
        extra(page)
        time.sleep(0.3)
    if shot:
        page.screenshot(path=os.path.join(OUT, shot), full_page=True)
        print("saved", shot)


def main():
    os.makedirs(OUT, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, args=["--no-sandbox"])
        page = b.new_page(viewport={"width": 1366, "height": 900})
        page.goto(URL)
        page.screenshot(path=os.path.join(OUT, "01_home.png"), full_page=True)
        print("saved 01_home.png")
        t1 = ("I will recieve the pakage tommorow. Their going to the park after lunch. "
              "Satya Nadella spoke about Azure in Hyderabad. The acress gave a stunning performance.")
        run(page, t1, "general", 0.5, click="recieve", shot="02_taskA_nonword_ranking.png")
        run(page, t1, "general", 0.5, click="acress", shot="03_taskA_ambiguous_candidates.png")

        def choose_actress(pg):
            pg.click("tr.cand[data-w='actress']")
        run(page, t1, "general", 0.5, click="acress", extra=choose_actress, shot="04_select_alternative.png")

        def reject_first(pg):
            pg.click("#annotated .tok[data-idx]:has-text('pakage')")
            time.sleep(0.2)
            pg.click("#bReject")
            pg.click("#finalize")
        run(page, "I will recieve the pakage tommorow. She is quiet happy with teh results.", "general", 0.5,
            extra=reject_first, shot="05_accept_reject_finalize.png")
        run(page, "He is taller then his brother. I would like a peace of cake. She could not decide weather to stay.",
            "general", 0.5, click="peace", shot="06_taskA_realword.png")
        sw = "Run npm install and start the dev server. The left pain shows the list of open files. Send an HTTP request with a URL parameter."
        run(page, sw, "general", 0.5, click="npm", shot="07_software_strategy1_general.png")
        run(page, sw, "software", 0.5, click="pain", shot="08_software_strategy2_domain.png")
        hc = ("The patient have a hx of hypertention. Increase the does of insulin if glucose remains high. "
              "An MRI of the knee was ordered. Hold metformin and start insluin 10 units qhs.")
        run(page, hc, "general", 0.5, click="qhs", shot="09_healthcare_strategy1_general.png")
        run(page, hc, "auto", 0.5, click="does", shot="10_healthcare_strategy2_autodetect.png")
        run(page, hc, "healthcare", 0.5, click="have", shot="11_healthcare_threshold_suggest_only.png")
        run(page, "The plane landed after a long fligt. The dog wagged it's tail happily.", "general", 0.5,
            click="fligt", shot="12_failure_case_fligt.png")
        # Failure case (evaluation sentence H13): a valid drug missing from the lexicon is "repaired"
        # into a listed look-alike drug with posterior 0.74 - above the healthcare tau of 0.70.
        # (The earlier "left pain -> pane" over-trust case disappeared once the leaked corpus line was removed.)
        run(page, "Start prednisolone 5 mg po daily for the flare.", "healthcare", 0.5, click="prednis",
            shot="13_failure_case_drug_lookalike.png")
        b.close()


if __name__ == "__main__":
    main()
