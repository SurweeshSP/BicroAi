import React from "react";
import bgImage from "../assets/supu.png";

function Home() {
  return (
    <section
      className="h-screen flex flex-col justify-center items-center text-center px-6 snap-start"
      style={{
        backgroundImage: `url(${bgImage})`,
        backgroundSize: "cover",
        backgroundPosition: "center",
        backgroundRepeat: "no-repeat",
      }}
    >
      <div className="bg-gradient-to-r from-[#b3b3b3] to-[#808080] p-10 rounded-2xl shadow-2xl">
        <h1 className="text-7xl font-extrabold text-white drop-shadow-lg mb-6">
          Bicro AI
        </h1>
        <p className="text-2xl text-black max-w-2xl font-poppins">
          Harnessing AI to classify species and analyze biodiversity effortlessly.
        </p>
      </div>
    </section>
  );
}

export default Home;
