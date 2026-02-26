import React from "react";

function Sidebar({ speciesData = [] }) {
  const speciesColors = {
    Euglena: "bg-green-500",
    Rotifer: "bg-pink-500",
    Diatom: "bg-orange-500",
    Copepod: "bg-blue-500",
    Default: "bg-gray-400",
  };

  return (
    <aside className="w-96 h-screen bg-gradient-to-b from-gray-100 to-gray-200 border-l shadow-xl flex flex-col rounded-l-2xl">
      <div className="p-6 border-b">
        <h2 className="text-3xl font-extrabold text-gray-900 tracking-tight">
          Bicro AI
        </h2>
        <p className="text-sm text-gray-600 mt-1 leading-relaxed">
          AI-powered Embedded Microscopy result analysis using live microscope feed.
        </p>
      </div>

      <div className="flex-1 overflow-y-auto px-6 py-4">
        <h3 className="text-lg font-semibold text-gray-800 mb-4 flex items-center gap-2">
          <span className="w-2 h-2 bg-blue-500 rounded-full animate-pulse"></span>
          Detected Species
        </h3>

        <div className="space-y-4">
          {speciesData.length > 0 ? (
            speciesData.map((species, index) => (
              <div
                key={index}
                className="flex items-center justify-between bg-white border rounded-xl p-4 shadow-md hover:shadow-lg transition-all duration-200"
              >
                <div className="flex items-center gap-3">
                  <span
                    className={`w-3 h-3 rounded-full ${
                      speciesColors[species.name] || speciesColors.Default
                    }`}
                  ></span>
                  <div>
                    <p className="font-semibold text-gray-900 text-base">
                      {species.name}
                    </p>
                    <p className="text-xs text-gray-500">
                      Observed {species.name.toLowerCase()} activity
                    </p>
                  </div>
                </div>
                <span className="px-3 py-1 text-sm font-bold bg-gray-100 text-gray-700 rounded-full shadow-sm">
                  {species.confidence}%
                </span>
              </div>
            ))
          ) : (
            <div className="text-center py-10 text-gray-500 text-sm border rounded-lg bg-white">
              No species detected yet...
            </div>
          )}
        </div>
      </div>

      <div className="p-6 border-t bg-white">
        <h4 className="font-semibold text-gray-800 mb-2">Biodiversity Report</h4>
        <p className="text-sm text-gray-600">
          Live monitoring of micro-organisms helps assess biodiversity health. Reports are auto-generated and updated during analysis.
        </p>
      </div>
    </aside>
  );
}

export default Sidebar;