import React from "react";

function Dashboard() {
  const data = {
    image: "https://placekitten.com/400/400",
    name: "Oscillatoria",
    species: "Oscillatoria spp.",
    biodiversity: "Not Evaluated",
    report:
      "Oscillatoria is a genus of cyanobacteria found in various aquatic environments. Its role in the ecosystem is not well understood.",
  };

  return (
    <section className="h-screen flex flex-col justify-center items-center px-6 bg-gradient-to-tr from-green-50 via-blue-50 to-purple-50 snap-start">
      <h2 className="text-5xl font-extrabold text-gray-900 mb-12 tracking-wider">
        Dashboard
      </h2>

      <div className="relative bg-white/50 backdrop-blur-lg shadow-2xl rounded-3xl p-10 max-w-lg w-full text-center transform transition-all duration-500 hover:scale-105 hover:shadow-3xl border border-white/30">
        <div className="relative w-48 h-48 mx-auto mb-6">
          <img
            src={data.image}
            alt={data.name}
            className="w-48 h-48 object-cover rounded-full border-4 border-gradient-to-r from-green-400 via-blue-400 to-purple-400 shadow-lg"
          />
          <span className="absolute -bottom-4 right-4 bg-green-500 text-white px-3 py-1 rounded-full text-sm shadow-md">
            New
          </span>
        </div>

        <h3 className="text-3xl font-bold text-gray-900 mb-1">{data.name}</h3>
        <p className="text-indigo-500 italic mb-4">{data.species}</p>

        <div className="mt-4 bg-white/70 p-5 rounded-2xl shadow-inner text-left">
          <p className="text-gray-800 mb-2">
            <span className="font-semibold">Biodiversity Status:</span>{" "}
            {data.biodiversity}
          </p>
          <p className="text-gray-700">{data.report}</p>
        </div>

        <button className="mt-6 bg-gradient-to-r from-green-400 to-blue-500 text-white font-semibold py-2 px-6 rounded-full shadow-lg hover:from-green-500 hover:to-blue-600 transition-colors duration-300">
          Learn More
        </button>
      </div>
    </section>
  );
}

export default Dashboard;