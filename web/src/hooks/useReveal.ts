import { useEffect, useRef, useState } from "react";

export function useReveal<T extends HTMLElement = HTMLElement>() {
  const ref = useRef<T | null>(null);
  const [visible, setVisible] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const checkVisible = () => {
      const rect = el.getBoundingClientRect();
      if (rect.top <= window.innerHeight + 120) {
        setVisible(true);
        return true;
      }
      return false;
    };

    if (checkVisible() || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting || entry.boundingClientRect.top <= window.innerHeight + 120) {
            setVisible(true);
            observer.disconnect();
            break;
          }
        }
      },
      { threshold: 0.01, rootMargin: "0px 0px 120px 0px" }
    );

    observer.observe(el);
    window.addEventListener("scroll", checkVisible, { passive: true });
    return () => {
      observer.disconnect();
      window.removeEventListener("scroll", checkVisible);
    };
  }, []);

  return { ref, visible };
}
