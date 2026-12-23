/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        monad: {
          bg: "#090812",
          card: "#131124",
          border: "#252142",
          purple: "#836EF9",
          purpleLight: "#A899FF",
        },
      },
    },
  },
  plugins: [],
};
