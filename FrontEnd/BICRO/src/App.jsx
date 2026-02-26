import React from "react";
import Navbar from "./components/Navbar"; // ⬅ new
import Home from "./components/Home";
import Upload from "./components/Upload";
import Dashboard from "./components/Dashboard";

function App() {
  return (
    <div className="flex flex-col bg-gray-100">
      {/* Navbar at the top */}
      <Navbar />

      {/* Main scrollable content */}
      <main className="flex-1 overflow-y-auto snap-y snap-mandatory h-screen">
        <Home />
        <Upload />
        <Dashboard />
      </main>
    </div>
  );
}

export default App;