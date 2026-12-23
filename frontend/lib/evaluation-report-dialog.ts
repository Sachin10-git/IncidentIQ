export type EvaluationReportDialogAction =
  | { type: "open" }
  | { type: "close" };

export function evaluationReportDialogReducer(
  state: boolean,
  action: EvaluationReportDialogAction,
): boolean {
  return action.type === "open";
}

export interface ScrollLockStyle {
  overflow: string;
  paddingRight: string;
  position: string;
  top: string;
  left: string;
  right: string;
  width: string;
}

export function createEvaluationScrollLock(options: {
  rootStyle: ScrollLockStyle;
  bodyStyle: ScrollLockStyle;
  appShell: { inert: boolean };
  scrollbarWidth: number;
  currentBodyPaddingRight: number;
  scrollY: number;
  restoreScroll: (scrollY: number) => void;
}) {
  const previousRootOverflow = options.rootStyle.overflow;
  const previousBodyStyle = {
    overflow: options.bodyStyle.overflow,
    paddingRight: options.bodyStyle.paddingRight,
    position: options.bodyStyle.position,
    top: options.bodyStyle.top,
    left: options.bodyStyle.left,
    right: options.bodyStyle.right,
    width: options.bodyStyle.width,
  };
  const previousInert = options.appShell.inert;

  options.rootStyle.overflow = "hidden";
  options.bodyStyle.overflow = "hidden";
  options.bodyStyle.position = "fixed";
  options.bodyStyle.top = `${-options.scrollY}px`;
  options.bodyStyle.left = "0";
  options.bodyStyle.right = "0";
  options.bodyStyle.width = "100%";
  options.appShell.inert = true;
  if (options.scrollbarWidth > 0) {
    options.bodyStyle.paddingRight = `${options.currentBodyPaddingRight + options.scrollbarWidth}px`;
  }

  return () => {
    options.rootStyle.overflow = previousRootOverflow;
    Object.assign(options.bodyStyle, previousBodyStyle);
    options.appShell.inert = previousInert;
    options.restoreScroll(options.scrollY);
  };
}

export interface DialogKeyboardEvent {
  key: string;
  shiftKey: boolean;
  preventDefault: () => void;
}

export interface DialogFocusTarget {
  focus: () => void;
}

export function handleEvaluationDialogKey(
  event: DialogKeyboardEvent,
  focusable: DialogFocusTarget[],
  active: DialogFocusTarget | null,
  close: () => void,
) {
  if (event.key === "Escape") {
    event.preventDefault();
    close();
    return;
  }
  if (event.key !== "Tab" || focusable.length === 0) return;

  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  if (event.shiftKey && active === first) {
    event.preventDefault();
    last.focus();
  } else if (!event.shiftKey && active === last) {
    event.preventDefault();
    first.focus();
  }
}

export function triggerEvaluationPrint(print: () => void) {
  print();
}
