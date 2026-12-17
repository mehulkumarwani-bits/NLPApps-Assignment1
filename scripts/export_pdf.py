"""export_pdf.py - prints the executed notebook HTML to PDF with headless Chrome (Playwright)."""
import os
import pathlib
import sys

from playwright.sync_api import sync_playwright

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = os.path.join(BASE, "NLPA1_PS4_Code_and_Output.html")
CSS = ("@page{size:A4;margin:11mm} body{font-size:11px}"
       " .jp-InputPrompt,.jp-OutputPrompt{display:none!important}"
       " pre,code,.highlight pre{font-family:'DejaVu Sans Mono',Menlo,Consolas,monospace!important;font-size:9.5px!important;"
       "white-space:pre-wrap!important;word-break:break-word}"
       " table{font-size:8px!important;width:100%!important;table-layout:fixed} td,th{white-space:normal!important;word-break:break-word;padding:2px 3px!important} .jp-OutputArea-output{overflow:visible!important} .jp-RenderedImage img{max-width:100%}")
with sync_playwright() as p:
    chrome = "/usr/bin/google-chrome" if os.path.exists("/usr/bin/google-chrome") else None
    b = p.chromium.launch(executable_path=chrome, args=["--no-sandbox"])
    pg = b.new_page()
    pg.goto(pathlib.Path(src).as_uri())
    pg.add_style_tag(content=CSS)
    pg.wait_for_timeout(1000)
    pg.pdf(path=src.replace(".html", ".pdf"), format="A4", print_background=True)
    b.close()
print("PDF written")
