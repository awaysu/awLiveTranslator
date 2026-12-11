// Port of the desktop reference (AwayMeetingTranslator src-tauri/src/translate.rs, struct Opus).
#include "mt.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <ctranslate2/translator.h>
#include <sentencepiece_processor.h>

namespace {

struct Mt {
  std::unique_ptr<ctranslate2::Translator> translator;
  sentencepiece::SentencePieceProcessor source;
  sentencepiece::SentencePieceProcessor target;
  std::string prefix;  // ">>cmn_Hant<<" when the vocabulary has it, else empty
  std::mutex lock;
};

void set_err(char *err, int errcap, const std::string &msg) {
  if (!err || errcap <= 0) return;
  size_t n = msg.size() < static_cast<size_t>(errcap - 1) ? msg.size() : static_cast<size_t>(errcap - 1);
  memcpy(err, msg.data(), n);
  err[n] = 0;
}

// Unicode White_Space, same set as Rust's char::is_whitespace.
bool is_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

// Decodes one code point at s[i]; len receives its byte length. Invalid bytes pass through singly.
uint32_t decode_at(const std::string &s, size_t i, size_t *len) {
  unsigned char b = static_cast<unsigned char>(s[i]);
  size_t n = b < 0x80 ? 1 : (b >> 5) == 0x6 ? 2 : (b >> 4) == 0xE ? 3 : (b >> 3) == 0x1E ? 4 : 1;
  if (i + n > s.size()) n = 1;
  *len = n;
  if (n == 1) return b;
  uint32_t c = b & (0xFF >> (n + 1));
  for (size_t k = 1; k < n; k++) c = (c << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
  return c;
}

std::string trim(const std::string &s) {
  size_t a = 0, b = s.size(), len;
  while (a < b && is_space(decode_at(s, a, &len))) a += len;
  while (b > a) {
    size_t p = b - 1;
    while (p > a && (static_cast<unsigned char>(s[p]) & 0xC0) == 0x80) p--;
    if (!is_space(decode_at(s, p, &len))) break;
    b = p;
  }
  return s.substr(a, b - a);
}

// Split after '.', '?' or '!' followed by whitespace/end, once the piece is at least 25 bytes;
// a tail shorter than 25 bytes joins the previous piece.
std::vector<std::string> split_sentences(const std::string &text) {
  std::vector<std::string> out;
  std::string cur;
  size_t i = 0;
  while (i < text.size()) {
    size_t len;
    uint32_t c = decode_at(text, i, &len);
    cur.append(text, i, len);
    i += len;
    if (c == '.' || c == '?' || c == '!') {
      size_t nl;
      bool boundary = i >= text.size() || is_space(decode_at(text, i, &nl));
      if (boundary) {
        std::string t = trim(cur);
        if (t.size() >= 25) {
          out.push_back(t);
          cur.clear();
        }
      }
    }
  }
  std::string tail = trim(cur);
  if (!tail.empty()) {
    if (!out.empty() && tail.size() < 25) {
      out.back().push_back(' ');
      out.back() += tail;
    } else {
      out.push_back(tail);
    }
  }
  return out;
}

bool ends_with_break(const std::string &s) {
  static const char *const marks[] = {"。", "？", "！", ".", "?", "!", "，", ","};
  for (const char *m : marks) {
    size_t n = strlen(m);
    if (s.size() >= n && s.compare(s.size() - n, n, m) == 0) return true;
  }
  return false;
}

std::string translate(Mt &mt, const std::string &text) {
  std::vector<std::vector<std::string>> batch;
  for (const std::string &sentence : split_sentences(text)) {
    std::vector<std::string> tokens;
    auto st = mt.source.Encode(sentence, &tokens);
    if (!st.ok()) throw std::runtime_error(st.ToString());
    tokens.push_back("</s>");
    if (!mt.prefix.empty()) tokens.insert(tokens.begin(), mt.prefix);
    batch.push_back(std::move(tokens));
  }
  std::string out;
  if (batch.empty()) return out;

  ctranslate2::TranslationOptions options;
  options.beam_size = 4;
  std::vector<ctranslate2::TranslationResult> results = mt.translator->translate_batch(batch, options);

  for (const auto &r : results) {
    std::string piece;
    if (!r.hypotheses.empty()) {
      auto st = mt.target.Decode(r.hypotheses[0], &piece);
      if (!st.ok()) throw std::runtime_error(st.ToString());
    }
    piece = trim(piece);
    if (piece.empty()) continue;
    if (!out.empty() && !ends_with_break(out)) out += "，";
    out += piece;
  }
  return out;
}

}  // namespace

extern "C" void *mt_load(const char *model_dir, int threads, char *err, int errcap) {
  try {
    if (!model_dir) throw std::runtime_error("model_dir is null");
    std::string dir(model_dir);
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    if (threads <= 0) threads = 4;

    std::unique_ptr<Mt> mt(new Mt());
    auto st = mt->source.Load(dir + "/source.spm");
    if (!st.ok()) throw std::runtime_error("source.spm: " + st.ToString());
    st = mt->target.Load(dir + "/target.spm");
    if (!st.ok()) throw std::runtime_error("target.spm: " + st.ToString());

    // opus-mt-en-zh covers several Chinese variants; ask for Traditional Mandarin when available.
    std::ifstream vf(dir + "/shared_vocabulary.json", std::ios::binary);
    if (vf) {
      std::stringstream ss;
      ss << vf.rdbuf();
      if (ss.str().find(">>cmn_Hant<<") != std::string::npos) mt->prefix = ">>cmn_Hant<<";
    }

    ctranslate2::ReplicaPoolConfig config;
    config.num_threads_per_replica = static_cast<size_t>(threads);
    mt->translator.reset(new ctranslate2::Translator(
        dir, ctranslate2::Device::CPU, ctranslate2::ComputeType::INT8, {0}, false, config));
    return mt.release();
  } catch (const std::exception &e) {
    set_err(err, errcap, e.what());
  } catch (...) {
    set_err(err, errcap, "unknown error");
  }
  return nullptr;
}

extern "C" int mt_translate(void *h, const char *text_utf8, char *out, int outcap, char *err, int errcap) {
  try {
    if (!h || !text_utf8 || !out || outcap <= 0) throw std::runtime_error("invalid argument");
    Mt *mt = static_cast<Mt *>(h);
    std::string res;
    {
      std::lock_guard<std::mutex> g(mt->lock);
      res = translate(*mt, text_utf8);
    }
    if (res.size() + 1 > static_cast<size_t>(outcap)) throw std::runtime_error("output buffer too small");
    memcpy(out, res.data(), res.size());
    out[res.size()] = 0;
    return static_cast<int>(res.size());
  } catch (const std::exception &e) {
    set_err(err, errcap, e.what());
  } catch (...) {
    set_err(err, errcap, "unknown error");
  }
  return -1;
}

extern "C" void mt_free(void *h) {
  try {
    delete static_cast<Mt *>(h);
  } catch (...) {
  }
}
