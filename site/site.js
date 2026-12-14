"use strict";

function setupExample() {
  const example = document.querySelector("#example");
  const command = example.querySelector("code");
  const heading = example.querySelector("h3");
  const excerpt = example.querySelector("p");
  const examples = [
    { heading: heading.textContent, excerpt: excerpt.textContent, exact: false },
    {
      heading: "[1] [handbook] API rate limits",
      excerpt: "...imit the API answers with HTTP 429 and error code RL-1007 along with a Retry-After header. Clients should back off and retry after the stated delay.",
      exact: true,
    },
    {
      heading: "[1] [handbook] Refund policy",
      excerpt: "Customers can ask for a refund within 14 days of purchase. Support approves refunds up to the original amount and the money returns to the original payment method in 5 to 10 business days.",
      exact: false,
    },
  ];
  const queries = [...document.querySelectorAll(".queries button")];
  const grep = document.querySelector('[data-mode="grep"]');
  const selected = button => button.getAttribute("aria-pressed") === "true";

  function render() {
    const index = queries.findIndex(selected);
    const query = queries[index].textContent;
    const result = examples[index];
    const empty = selected(grep) && !result.exact;
    command.textContent = 'ragrep "' + query + '"' + (selected(grep) ? " -m grep" : "") + " -n 1";
    heading.textContent = empty ? "0 chunks match '" + query + "'" : result.heading;
    excerpt.textContent = empty ? "" : result.excerpt;
  }

  for (const group of document.querySelectorAll('.console [role="group"]')) {
    group.hidden = false;
    for (const button of group.children) {
      button.addEventListener("click", () => {
        if (selected(button)) return;
        group.querySelector('[aria-pressed="true"]').setAttribute("aria-pressed", "false");
        button.setAttribute("aria-pressed", "true");
        render();
      });
    }
  }
}

function setupCopy() {
  if (!navigator.clipboard) return;
  const status = document.querySelector("#status");
  let timer;
  for (const command of document.querySelectorAll(".command")) {
    const button = document.createElement("button");
    button.innerHTML = '<svg aria-hidden="true"><use href="#copy"/></svg>';
    button.setAttribute("aria-label", "Copy command");
    button.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(command.querySelector("code").textContent);
        status.textContent = "Command copied";
      } catch {
        status.textContent = "Select and copy the command manually.";
      }
      clearTimeout(timer);
      timer = setTimeout(() => { status.textContent = ""; }, 3500);
    });
    command.append(button);
  }
}

setupExample();
setupCopy();
