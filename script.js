(() => {
  const carousel = document.querySelector("[data-carousel]");
  if (carousel) {
    const slides = [...carousel.querySelectorAll("[data-slide]")];
    const dots = [...carousel.querySelectorAll("[data-dot]")];
    const previous = carousel.querySelector("[data-prev]");
    const next = carousel.querySelector("[data-next]");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    let current = 0;
    let timer;

    const show = (index) => {
      current = (index + slides.length) % slides.length;
      slides.forEach((slide, position) => {
        const active = position === current;
        slide.hidden = !active;
        slide.classList.toggle("is-active", active);
      });
      dots.forEach((dot, position) => {
        const active = position === current;
        dot.classList.toggle("is-active", active);
        dot.toggleAttribute("aria-current", active);
      });
    };

    const stop = () => window.clearInterval(timer);
    const start = () => {
      stop();
      if (!reducedMotion) {
        timer = window.setInterval(() => show(current + 1), 6500);
      }
    };

    previous.addEventListener("click", () => {
      show(current - 1);
      start();
    });
    next.addEventListener("click", () => {
      show(current + 1);
      start();
    });
    dots.forEach((dot, index) => {
      dot.addEventListener("click", () => {
        show(index);
        start();
      });
    });
    carousel.addEventListener("keydown", (event) => {
      if (event.key === "ArrowLeft") {
        show(current - 1);
      }
      if (event.key === "ArrowRight") {
        show(current + 1);
      }
    });
    carousel.addEventListener("mouseenter", stop);
    carousel.addEventListener("mouseleave", start);
    carousel.addEventListener("focusin", stop);
    carousel.addEventListener("focusout", start);

    show(0);
    start();
  }

  const copyButton = document.querySelector("[data-copy]");
  const bibtex = document.querySelector("#bibtex");
  if (copyButton && bibtex) {
    copyButton.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(bibtex.textContent);
        copyButton.textContent = "Copied";
        window.setTimeout(() => {
          copyButton.textContent = "Copy BibTeX";
        }, 1800);
      } catch {
        copyButton.textContent = "Select text to copy";
      }
    });
  }
})();
