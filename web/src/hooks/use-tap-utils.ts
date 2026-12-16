import { useCallback } from "react";

interface TapUtils {
  handleTouchStart: (
    event: React.TouchEvent<Element>,
    onClick: () => void,
  ) => void;
}

const useTapUtils = (): TapUtils => {
  const handleTouchStart = useCallback(
    (event: React.TouchEvent<Element>, onClick: () => void) => {
      event.preventDefault();

      const element = event.target as Element;
      const { clientX, clientY } = event.changedTouches[0];

      const rect = element.getBoundingClientRect();
      if (
        clientX >= rect.left &&
        clientX <= rect.right &&
        clientY >= rect.top &&
        clientY <= rect.bottom
      ) {
        onClick();
      }
    },
    [],
  );

  return { handleTouchStart };
};

export default useTapUtils;
