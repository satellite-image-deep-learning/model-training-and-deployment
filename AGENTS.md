# Maintaining this catalogue

Follow [CONTRIBUTING.md](CONTRIBUTING.md) and the [usability rubric](USABILITY.md). Assess every new or replacement external README link with the contributor LLM prompt, including tutorials and references. Check for redirects and duplicates first.

Update README.md and USABILITY.csv together. Keep detailed evidence in the CSV, preserve retired rows and use 3–10 word comments only for yellow and red. Sort each section by green, yellow, red and unmarked. Verify mutable claims such as accelerator quotas, pricing and service availability against provider documentation.

Run `python3 -I -m unittest discover -s .github/scripts`. Supply the reports for new links and leave personal confirmation to the contributor.
