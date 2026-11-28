# Vendored browser libraries (served offline by web_node)

Copied unchanged on 2026-11-28. The page loads them through the import map in `../index.html`.

| library | version | license | files | from |
|---|---|---|---|---|
| three.js | 0.160.0 | MIT (`three/LICENSE`) | `build/three.module.min.js` → `three/three.module.min.js`; `examples/jsm/controls/OrbitControls.js`; `examples/jsm/loaders/ColladaLoader.js`, `STLLoader.js`, `TGALoader.js` (ColladaLoader imports it) | https://cdn.jsdelivr.net/npm/three@0.160.0/ |
| urdf-loader | 0.12.3 | Apache-2.0 (`urdf-loader/LICENSE`) | `src/URDFLoader.js`, `src/URDFClasses.js` | https://cdn.jsdelivr.net/npm/urdf-loader@0.12.3/ ; LICENSE (not in the npm package) from https://raw.githubusercontent.com/gkjohnson/urdf-loaders/v0.12.3/LICENSE |

sha256:
```
5a44a9e86a2a0fb11933eed69bc2cd33c76a496854c1aed6ed776efa87d7b064  three/examples/jsm/controls/OrbitControls.js
f188ae4f2891b9c689ab9b7c5ece2722e149f5d69b8ec6d43a474e510b3c88b1  three/examples/jsm/loaders/ColladaLoader.js
896d006a48b8f125385a485ccae154dadee801a953f0b45ceffe7ddd8a29ca93  three/examples/jsm/loaders/STLLoader.js
ce938459ed99d5234f9665270cca8552464d0d1703a094e49760631e6b14c7a3  three/examples/jsm/loaders/TGALoader.js
852e0e8699169bf9f6fdc6bda3e682d078dcbc738b5d33e74df594721bff271d  three/LICENSE
3e690ac7d180b0aadf0891bea39eec643e29e2d3e75c99b18689518665f69ba6  three/three.module.min.js
12ab00e5637ce70e16be1f6693dfa5f9b7a4fe0f5f976a0329477d0c32d53e86  urdf-loader/LICENSE
d5112785611d360b501e824a4811252a57a0a44b761138daa6a35041b06bd569  urdf-loader/URDFClasses.js
78e0ffe5edc0780a2885b1be9103fc40d8ca86c72946212db23c39b961e49bf2  urdf-loader/URDFLoader.js
```
