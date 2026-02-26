import React, { useEffect, useState } from "react";
import Sidebar from "./Sidebar";

function Upload() {
  const [speciesData, setSpeciesData] = useState([]);

  useEffect(() => {
    // Poll backend API every 3 seconds for detection results
    const interval = setInterval(async () => {
      try {
        const res = await fetch("http://localhost:5000/api/results");
        const data = await res.json();
        setSpeciesData(data.results);
      } catch (err) {
        console.error("Error fetching species data:", err);
      }
    }, 3000);

    return () => clearInterval(interval);
  }, []);

  return (
    <section className="h-screen flex bg-white shadow-inner snap-start">
      {/* Left side: Live Microscope Feed */}
      <div className="flex-1 flex flex-col justify-center items-center px-6">
        <h2 className="text-4xl font-semibold text-gray-800 mb-6">
          Live Microscope Feed
        </h2>

        {/* Bigger but centered feed */}
        <div className="relative w-[900px] h-[600px] bg-black rounded-lg shadow-lg">
          <video
            src="http://<raspberry-pi-ip>:8080/stream.mjpg"
            className="w-full h-full object-contain rounded-lg"
            autoPlay
            muted
            controls={false}
          />
          <span className="absolute top-2 right-2 bg-green-500 text-white text-xs px-2 py-1 rounded">
            ● Live
          </span>
        </div>
      </div>

      {/* Sidebar with fixed width */}
      <div className="w-96">
        <Sidebar speciesData={speciesData} />
      </div>
    </section>
  );
}

export default Upload;
