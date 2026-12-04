// Only handles the authored public diagram links in the current page.
if (!document.documentElement.dataset.architectureTooltips) {
  document.documentElement.dataset.architectureTooltips = "ready";
  let active, anchor;
  const diagramLink = (target) => target.closest?.(".architecture-map a[aria-describedby]");
  function hide() {
    if (active?.matches(":popover-open")) active.hidePopover();
    active = anchor = undefined;
  }
  function show(link) {
    if (!link || anchor === link) return;
    hide();
    const tip = document.getElementById(link.getAttribute("aria-describedby"));
    if (!tip) return;
    anchor = link;
    active = tip;
    tip.showPopover();
    const rect = link.getBoundingClientRect();
    const top = rect.bottom + tip.offsetHeight <= innerHeight - 8
      ? rect.bottom : Math.max(8, rect.top - tip.offsetHeight);
    const left = Math.max(8, Math.min(rect.left, innerWidth - tip.offsetWidth - 8));
    tip.style.left = left + "px";
    tip.style.top = top + "px";
  }
  document.addEventListener("pointerover", (event) => {
    if (event.pointerType !== "touch" && matchMedia("(any-hover: hover)").matches) {
      show(diagramLink(event.target));
    }
  });
  document.addEventListener("focusin", (event) => {
    const link = diagramLink(event.target);
    if (link?.matches(":focus-visible")) show(link);
  });
  document.addEventListener("pointerout", (event) => {
    if ((active?.contains(event.target) || diagramLink(event.target) === anchor)
      && !active?.contains(event.relatedTarget) && !anchor?.contains(event.relatedTarget)
      && document.activeElement !== anchor) hide();
  });
  document.addEventListener("focusout", (event) => {
    if (event.target === anchor && !anchor.matches(":hover") && !active?.matches(":hover")) hide();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && active) hide();
  });
  document.addEventListener("scroll", hide, true);
}
