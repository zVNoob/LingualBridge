# Models (not in git)

The model files are 3.0 GB (the largest 1.4 GB) and are not stored in this repository. Get them from the offline
package on Google Drive, **`LingualBridge.tar.xz`**: https://drive.google.com/drive/folders/1P6WGzBIx4_YqjPX4suEpygSESD-evS_H?usp=sharing. It contains this same folder with the models in place.

From the repository root, after downloading `LingualBridge.tar.xz` next to it:

```sh
tar -xJf ../LingualBridge.tar.xz ship/models            # about 3 GB
cp -r ship/models/. models/ && rm -rf ship
grep '  ./models/' MANIFEST.sha256 | sha256sum -c   # every line should say OK
```

Only `build.sh` and `install.sh` need them. The app (`LingualBridge.apk`, on the same Drive) has them inside.

| File | Size | sha256 |
|---|---|---|
| `asr/mmproj-q8_0.gguf` | 339.2 MB | `46c1d533af3f354ceb37ce855dbceff7da7fa7cf1e6a523df3b13440bd164c0d` |
| `asr/qwen3-asr-1.7b-4lang-r7-q4km.gguf` | 1023.0 MB | `98ddfef040a5ac0176d8cf17281b96829f4f814ccf4cd5fa5e3adaa40fab13dc` |
| `mt/hy-mt2-1.8b-q6_k.gguf` | 1406.5 MB | `31d752d8e36087672cfd1cdff1a51e10b11e109da1bcdabb232837d5a4defcb2` |
| `tts/en_US-ryan-medium.onnx` | 60.3 MB | `33b53106e049f68a51f014e4fa10bf5a04e0f7d6668692dc05228cc4554c1d71` |
| `tts/en_US-ryan-medium.onnx.json` | 5.3 kB | `774482143a035ce5ec26e3546b50f079de282b27eb3f8498b8a03906edbfe564` |
| `tts/piper_ko_female_v1.onnx` | 60.6 MB | `87761de9a1b1ae548d3b099304620f400e92c49e828befa172331b42e9c7ee2d` |
| `tts/piper_ko_female_v1.onnx.json` | 4.9 kB | `e6257ee2956315e515b90b358b176195bd416ff3dd9174d3b66250d95d86164b` |
| `tts/vi_VN-csa-voice-piper-v3-medium.onnx` | 73.5 MB | `99424831c88afec929eba3aef83a1b3d92f261b0bdc771bc2458f7f1ba63b6d2` |
| `tts/vi_VN-csa-voice-piper-v3-medium.onnx.json` | 4.8 kB | `919c6f45f16e6549e5f72ae4961bf191abbb661830574e7786ab13da496a408e` |
| `tts/zh_CN-huayan-medium.onnx` | 60.3 MB | `9929917bf8cabb26fd528ea44d3a6699c11e87317a14765312420be230be0f3d` |
| `tts/zh_CN-huayan-medium.onnx.json` | 4.7 kB | `d521dc45504a8ccc99e325822b35946dd701840bfb07e3dbb31a40929ed6a82b` |
| `vad/silero_vad.onnx` | 2.2 MB | `2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f` |

What they are and their licences: the main `README.md` ("What is in this folder") and `LICENSES.md`.
