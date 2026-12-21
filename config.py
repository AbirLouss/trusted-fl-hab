"""Settings used in the article."""

WINDOW = 14          # past sampling dates used as input
EMB, HID, DROP = 32, 64, 0.3
ROUNDS = 40          # communication rounds
LOCAL_EPOCHS = 2     # local epochs per round
LR, BATCH = 1e-3, 32
SEEDS = [0, 1, 2, 3, 4]

FR = ["Depth", "Salinity", "Temperature", "River_flow", "Turbidity", "Irradiance"]

# name: (file, target column, input variables, log-transform target, (alert level, lower level))
CLIENTS = {
    "Alexandrium minutum": ("alexandrium_minutum.csv", "Alexandrium_minutum", FR, True, (1e4, 1e3)),
    "Pseudo-nitzschia australis": ("pseudo_nitzschia_australis.csv", "Pseudonitzschia_australis", FR, True, (1e5, 1e3)),
    "Pseudo-nitzschia fraudulenta": ("pseudo_nitzschia_fraudulenta.csv", "Pseudonitzschia_fraudulenta", FR, True, (1e5, 1e3)),
    "Karenia brevis": ("karenia_brevis.xlsx", "Karenia_brevis",
                       ["LATITUDE", "LONGITUDE", "SAMPLE_DEPTH", "SALINITY", "WATER_TEMP"], True, (1e5, 1e3)),
    "Microcystins": ("microcystins.xlsx", "Microcystins",
                     ["Lat", "Long", "Depth", "Secchi", "Water_Temp"], False, (8.0, 1.0)),
}
