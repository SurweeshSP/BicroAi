import React from "react";

function Navbar() {
  return (
    <nav className="w-full bg-white shadow-md px-6 py-4 flex items-center justify-between">
      {/* Logo with darker gradient text */}
      <h1 className="text-2xl font-extrabold bg-gradient-to-r from-[#3a3a3a] to-[#1a1a1a] bg-clip-text text-transparent">
        Bicro AI
      </h1>

      {/* Navigation links with darker gradient text */}
      <div className="flex items-center gap-6 font-semibold">
        <a
          href="#home"
          className="bg-gradient-to-r from-[#3a3a3a] to-[#1a1a1a] bg-clip-text text-transparent hover:opacity-80"
        >
          Home
        </a>
        <a
          href="#live-analysis"
          className="bg-gradient-to-r from-[#3a3a3a] to-[#1a1a1a] bg-clip-text text-transparent hover:opacity-80"
        >
          Live Analysis
        </a>
        <a
          href="#dashboard"
          className="bg-gradient-to-r from-[#3a3a3a] to-[#1a1a1a] bg-clip-text text-transparent hover:opacity-80"
        >
          Dashboard
        </a>
      </div>
    </nav>
  );
}

export default Navbar;
