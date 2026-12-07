import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        midnight: "#091522",
        atlantic: "#10283B",
        ocean: "#183D55",
        gold: "#C5A46D",
        champagne: "#E4D3B2",
        ivory: "#F4EFE5",
        paper: "#EAE1D2",
        slateMuted: "#8493A0",
        survived: "#4C9A83",
        perished: "#B76B66",
        perishedDark: "#DF948D",
        perishedInk: "#8B3224",
        neutralData: "#82909B",
      },
      fontFamily: {
        serif: ["var(--font-cormorant)", "Georgia", "serif"],
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        mono: ["var(--font-plex-mono)", "ui-monospace", "monospace"],
      },
      transitionTimingFunction: {
        editorial: "cubic-bezier(0.16, 1, 0.3, 1)",
      },
    },
  },
  plugins: [],
};

export default config;
