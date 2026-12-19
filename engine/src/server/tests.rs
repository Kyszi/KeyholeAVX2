use super::http::foreign;

#[test]
fn call_markup_in_the_log() {
    use super::{generate::Answer, repeats::markup};
    use crate::server::conversation::{Call, Tool};
    use crate::json::Json;
    let tools = [Tool { name: "Read".into(), description: String::new(), parameters: Json::Null }];
    let call = |name: &str, arguments: &str| Call { name: name.into(), arguments: arguments.into() };
    let fine = Answer { reasoning: "Hm.".into(), content: "Reading.".into(), calls: vec![call("Read", r#"{"path":"a"}"#)] };
    assert_eq!(markup(&fine, &tools, &Default::default()), None);
    // A block that went out as text, a tag in the thinking, a call of no declared tool, a call cut off.
    let odd = Answer { reasoning: "I call <function=Read> now.".into(), content: "<tool_call>\n{}\n</tool_call>".into(), calls: vec![call("Raed", "{}"), call("Read", r#"{"path":"a"#)] };
    let mut m = crate::qwen::Markup { unread: 1, ..Default::default() };
    m.shapes[crate::qwen::Shape::NoFunctionEnd as usize] = 1;
    let want = "blocks that gave no call 1, tags as text in the answer 1, tags as text in the thinking 1, calls of no declared tool 1, calls whose arguments are no JSON object 1; read as calls: calls without </function> 1";
    assert_eq!(markup(&odd, &tools, &m).as_deref(), Some(want));
    let mut read = crate::qwen::Markup::default();
    (read.shapes[crate::qwen::Shape::Json as usize], read.shapes[crate::qwen::Shape::Spelling as usize]) = (2, 1);
    assert_eq!(markup(&fine, &tools, &read).as_deref(), Some("read as calls: calls as JSON in the wrapper 2, names by their spelling 1"));
}

/// Where `tokens` first loop by `rule`: after how many of them, the period and the count; None if nowhere.
fn first_loop(tokens: &[u32], rule: (usize, usize)) -> Option<(usize, usize, usize)> {
    let mut r = super::repeats::Repeats::new();
    tokens.iter().enumerate().find_map(|(k, &t)| {
        r.push(t);
        r.looped(rule).map(|(period, n)| (k + 1, period, n))
    })
}

#[test]
fn a_loop_is_told_by_its_period_and_its_length() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    // `start` tokens that do not repeat, then a cycle of `period` tokens `copies` times over.
    let text = |start: u32, period: u32, copies: u32| -> Vec<u32> { (0..start).map(|k| 1000 + k).chain((0..period * copies).map(|k| k % period)).collect() };
    // A loop is found at the token that makes it, by its smallest period: a cycle of 3 is also one of 6, 9 and so on.
    for period in [1, 2, 3, 37, 200] {
        let t = text(50, period, 3000 / period + 4);
        assert_eq!(first_loop(&t, LOOP_THINKING), Some((50 + period as usize + 600, period as usize, 600)), "period {period}");
        assert_eq!(first_loop(&t, LOOP_REPLY), Some((50 + period as usize + 2000, period as usize, 2000)), "period {period}");
    }
    // A period past thinking's longest is a loop of the reply's only, and one past that none.
    let t = text(50, 201, 20);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, Some((50 + 201 + 2000, 201, 2000))));
    assert_eq!((first_loop(&text(0, 400, 7), LOOP_REPLY), first_loop(&text(0, 401, 20), LOOP_REPLY)), (Some((2400, 400, 2000)), None));
    // Honest repeats below the counts: one token short; a passage of 200 written three times (two copies after it),
    // and of any length written twice; 40 equal rows of a table; 600 zeros of an array, a loop in thinking only.
    let t = text(10, 5, 130);
    assert_eq!((first_loop(&t[..10 + 5 + 599], LOOP_THINKING), first_loop(&t[..10 + 5 + 600], LOOP_THINKING)), (None, Some((615, 5, 600))));
    assert_eq!(first_loop(&text(0, 200, 3), LOOP_THINKING), None);
    assert_eq!(first_loop(&text(0, 1500, 2), LOOP_REPLY), None);
    let rows: Vec<u32> = "| 0 | 0 | 0 |\n".repeat(40).bytes().map(u32::from).collect();
    assert_eq!(first_loop(&rows, LOOP_THINKING), None);
    let zeros: Vec<u32> = "0, ".repeat(600).bytes().map(u32::from).collect();
    assert_eq!((first_loop(&zeros, LOOP_REPLY), first_loop(&zeros, LOOP_THINKING).map(|l| l.1)), (None, Some(3)));
    // Near-loops: the same line numbered, and a cycle with one token changed in every fifth copy.
    let numbered: Vec<u32> = (0..2000).map(|k| format!("{k}: the same line again\n")).collect::<String>().bytes().map(u32::from).collect();
    assert_eq!(first_loop(&numbered, LOOP_REPLY), None);
    let mut t = text(0, 100, 100);
    (0..t.len()).step_by(500).for_each(|k| t[k + 7] = 5000);
    assert_eq!((first_loop(&t, LOOP_THINKING), first_loop(&t, LOOP_REPLY)), (None, None));
    let mut r = super::repeats::Repeats::new();
    (0..100_000u32).for_each(|k| r.push(k % 7));
    assert_eq!(r.looped(LOOP_REPLY), Some((7, 100_000 - 7)), "a run counts on");
    // What it costs a token where nothing repeats, as `Server::generate` asks: a push and both rules, every count
    // read. 100,000 tokens take far under a second, where one of the model's takes 8 to 25 ms.
    let t0 = std::time::Instant::now();
    let mut r = super::repeats::Repeats::new();
    for k in 0..100_000u32 {
        r.push(k.wrapping_mul(2_654_435_761)); // all of them different
        assert!(r.looped(LOOP_REPLY).is_none() && r.looped(LOOP_THINKING).is_none());
    }
    eprintln!("the guard: {:.2} us a token", t0.elapsed().as_secs_f64() * 10.0);
    assert!(t0.elapsed().as_secs_f64() < 1.0, "{:?}", t0.elapsed());
}

/// Honest text never trips the guard: the tokenizer's fixture (code, docs and Wikipedia as llama.cpp cuts them into
/// Flash-Next's tokens) and the replies of the reader's fixture.
#[test]
fn honest_text_is_no_loop() {
    use super::repeats::{LOOP_REPLY, LOOP_THINKING};
    let b = include_bytes!("../../fixtures/qwen-texts.bin");
    let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let (mut at, mut texts) = (4, vec![]);
    for _ in 0..word(0) {
        texts.push((0..word(at)).map(|k| word(at + 4 + 4 * k) as u32).collect::<Vec<u32>>());
        at += 4 + 4 * word(at);
    }
    assert!(texts.len() == 329 && at == b.len());
    let Ok(crate::json::Json::Array(replies)) = crate::json::Json::parse(include_str!("../../fixtures/qwen-replies.json")) else { panic!("qwen-replies.json") };
    for r in &replies {
        let Some(crate::json::Json::Array(reply)) = r.get("reply") else { panic!("a reply's tokens") };
        texts.push(reply.iter().map(|t| match t { crate::json::Json::Array(pair) => pair[0].number().unwrap() as u32, _ => panic!("[id, hex]") }).collect());
    }
    for (k, t) in texts.iter().enumerate() {
        assert_eq!((first_loop(t, LOOP_THINKING), first_loop(t, LOOP_REPLY)), (None, None), "text {k}");
    }
}

#[test]
fn a_web_page_is_not_answered() {
    for host in [None, Some("127.0.0.1"), Some("127.0.0.1:8080"), Some("localhost"), Some("localhost:8080"), Some("[::1]"), Some("[::1]:8080")] {
        assert_eq!(foreign(host, None), None, "{host:?}");
    }
    // A name that points at this PC, a name that only begins like its address, a port that is no number.
    for host in ["evil.example", "evil.example:8080", "127.0.0.1.evil.example", "localhost.evil.example:8080", "127.0.0.1:evil.example", "192.168.1.5:8080", "localhost:", ""] {
        assert!(foreign(Some(host), None).is_some(), "{host:?}");
    }
    // Every page has an origin: another site's, a file's or a frame's ("null"), another port's of this PC.
    for origin in ["http://evil.example", "null", "http://127.0.0.1:3000", "http://localhost:8080"] {
        assert!(foreign(Some("127.0.0.1:8080"), Some(origin)).is_some(), "{origin:?}");
    }
}

/// Another device is answered with the key alone, sent as either API sends one; this PC's programs need none, also where
/// there is one; and a web page is refused wherever it is.
#[test]
fn another_device_needs_the_key() {
    use super::http::refused;
    let key = "0123456789abcdefABCDEF";
    let asked = |from: &str, headers: &[(&str, &'static str)], key: &str| {
        refused(from.parse().unwrap(), |name| headers.iter().find(|(k, _)| *k == name).map(|(_, v)| *v), key).map(|(status, _)| status)
    };
    let at = ("host", "192.168.1.5:8080");
    for sent in [("authorization", "Bearer 0123456789abcdefABCDEF"), ("authorization", "bearer  0123456789abcdefABCDEF"), ("x-api-key", "0123456789abcdefABCDEF")] {
        assert_eq!(asked("192.168.1.20", &[at, sent], key), None, "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, ("origin", "http://192.168.1.5:3000"), sent], key), Some(403), "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, sent], ""), Some(401), "a server without a key, {sent:?}");
    }
    // Claude Code sends both headers where it holds two keys: one that is right is enough.
    assert_eq!(asked("192.168.1.20", &[at, ("authorization", "Bearer another"), ("x-api-key", "0123456789abcdefABCDEF")], key), None);
    for sent in [("accept", "*/*"), ("authorization", "Bearer 0123456789abcdefabcdef"), ("authorization", "Bearer 0123456789abcdefABCDE"), ("authorization", "Bearer "), ("authorization", "0123456789abcdefABCDEF"), ("x-api-key", "")] {
        assert_eq!(asked("192.168.1.20", &[at, sent], key), Some(401), "{sent:?}");
        assert_eq!(asked("192.168.1.20", &[at, sent], ""), Some(401), "a server without a key, {sent:?}");
    }
    // This PC's programs: as without a key, and no key lets a name that only points here in.
    assert_eq!(asked("127.0.0.1", &[("host", "127.0.0.1:8080")], key), None);
    assert_eq!(asked("127.0.0.1", &[("host", "evil.example:8080"), ("x-api-key", "0123456789abcdefABCDEF")], key), Some(403));
    assert_eq!(asked("192.168.1.5", &[at], key), Some(401), "this PC by its address in the network is as another device");
}

/// What a stream says while it has nothing to say is a chunk that holds a comment alone, which a client skips.
#[test]
fn a_quiet_stream_says_that_it_is_alive() {
    use super::http::{alive, event};
    use std::io::Read;
    let (s, client) = connection(|mut c| {
        let mut said = String::new();
        c.read_to_string(&mut said).unwrap();
        assert_eq!(said, "b\r\n: working\n\n\r\n9\r\ndata: 1\n\n\r\n");
    });
    alive(&s).unwrap();
    event(&s, "1").unwrap();
    drop(s);
    client.join().unwrap();
}

/// A connection to a listener of this PC, with what `client` does on the other end in a thread of its own: the
/// server's end, and the thread.
fn connection(client: impl FnOnce(std::net::TcpStream) + Send + 'static) -> (std::net::TcpStream, std::thread::JoinHandle<()>) {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let at = listener.local_addr().unwrap();
    let thread = std::thread::spawn(move || client(std::net::TcpStream::connect(at).unwrap()));
    (listener.accept().unwrap().0, thread)
}

/// A web page's request is refused without its body being held: here it says 400 MB and sends 10 bytes, and the
/// refusal is still 403, where the server made room for 400 MB and then found the body cut off.
#[test]
fn a_web_pages_body_is_not_held() {
    use super::http::{read_request, WAITS};
    use std::io::Write;
    let head = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nOrigin: http://evil.example\r\nContent-Length: 400000000\r\n\r\n0123456789";
    let (s, client) = connection(move |mut c| c.write_all(head.as_bytes()).unwrap());
    assert!(matches!(read_request(&s, WAITS, "", &Default::default()), Err((403, _))));
    client.join().unwrap();
    // The same request from a program is read as before, and its body cut off is a 400.
    let head = "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8080\r\nContent-Length: 400\r\n\r\n0123456789";
    let (s, client) = connection(move |mut c| c.write_all(head.as_bytes()).unwrap());
    assert!(matches!(read_request(&s, WAITS, "", &Default::default()), Err((400, _))));
    client.join().unwrap();
}

/// A request sent to the server at `at`, and its whole answer.
fn ask(at: std::net::SocketAddr, request: &str) -> String {
    use std::io::{Read, Write};
    let mut c = std::net::TcpStream::connect(at).unwrap();
    c.write_all(request.as_bytes()).unwrap();
    let mut said = String::new();
    c.read_to_string(&mut said).unwrap();
    said
}

/// What needs no model is answered while the model loads and while it works: before the door, all of it waited until the
/// reply being written had ended.
#[test]
fn the_door_answers_while_the_model_loads_and_works() {
    use super::door::{Door, To};
    use std::io::Write;
    use std::net::{TcpListener, TcpStream};
    let wait = || std::thread::sleep(std::time::Duration::from_millis(150));
    let door = Door::open(TcpListener::bind("127.0.0.1:0").unwrap(), String::new()).unwrap();
    let at = door.at;
    let get = move |path: &str| ask(at, &format!("GET {path} HTTP/1.1\r\nHost: {at}\r\n\r\n"));
    let post = |path: &str| {
        let mut c = TcpStream::connect(at).unwrap();
        c.write_all(format!("POST {path} HTTP/1.1\r\nHost: {at}\r\nContent-Length: 2\r\n\r\n{{}}").as_bytes()).unwrap();
        c
    };
    // The model loads: /health says so, beside a client that sends nothing, and the model's name waits for the load.
    let _silent = TcpStream::connect(at).unwrap();
    let loading = get("/health");
    assert!(loading.starts_with("HTTP/1.1 503 Service Unavailable\r\n") && loading.ends_with(r#"{"status":"loading"}"#), "{loading}");
    let models = std::thread::spawn(move || get("/v1/models"));
    wait();
    assert!(!models.is_finished());
    door.loaded("the model".into(), "built-in");
    assert!(models.join().unwrap().ends_with("\r\n\r\nthe model"));
    assert!(get("/health").ends_with(r#"{"status":"ok","busy":false,"tune":"built-in"}"#), "{}", get("/health"));
    // A request is with the model, and what needs none is answered all the same.
    let _chat = post("/v1/chat/completions");
    let asked = door.next().unwrap();
    assert!(matches!(asked.to, To::Chat) && asked.body == b"{}");
    assert!(get("/health").ends_with(r#"{"status":"ok","busy":true,"tune":"built-in"}"#), "{}", get("/health"));
    assert!(get("/v1/models?of=it").starts_with("HTTP/1.1 200 OK\r\n"));
    assert!(get("/v1/nothing").starts_with("HTTP/1.1 404 "));
    assert!(ask(at, "GET /health HTTP/1.1\r\nHost: evil.example\r\n\r\n").starts_with("HTTP/1.1 403 "));
    // A request whose client goes away while it waits never reaches the model; the one after it does.
    drop(post("/v1/messages"));
    wait();
    let _count = post("/v1/messages/count_tokens");
    drop(asked);
    assert!(matches!(door.next().unwrap().to, To::Count));
}

/// The network's other devices let in and shut out while the engine runs (`POST /keyhole/lan`), by this PC's own programs
/// alone, and on this PC's addresses as they change: a key too short is refused; each address named gets a listener at
/// the door's port, one no longer named has its listener ended and its port freed (the app names this PC's addresses
/// again as they change: before, a listener once opened stayed until the switch was turned off, and one opened for an
/// address that had gone could not be ended); an answer without "at" keeps them; a key of "" shuts them all. This PC's
/// own addresses 127.0.0.2 and 127.0.0.3 stand in for a network's, since another device's cannot be made here.
#[test]
fn other_devices_are_let_in_on_this_pcs_addresses_as_they_change() {
    use super::door::Door;
    use std::net::{SocketAddr, TcpListener, TcpStream};
    use std::time::Duration;
    let door = Door::open(TcpListener::bind("127.0.0.1:0").unwrap(), String::new()).unwrap();
    let at = door.at;
    let lan = |body: &str| ask(at, &format!("POST /keyhole/lan HTTP/1.1\r\nHost: {at}\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    let (two, three): (SocketAddr, SocketAddr) = (format!("127.0.0.2:{}", at.port()).parse().unwrap(), format!("127.0.0.3:{}", at.port()).parse().unwrap());
    let open = |a: SocketAddr| TcpStream::connect_timeout(&a, Duration::from_millis(500)).is_ok();
    let short = lan(r#"{"key": "short"}"#);
    assert!(short.starts_with("HTTP/1.1 400 ") && short.contains("16 characters"), "{short}");
    assert!(lan(r#"{"at": []}"#).starts_with("HTTP/1.1 400 "));
    assert!(!open(two) && !open(three));
    let on = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2", "not an address", "0.0.0.0", "127.0.0.2"]}"#);
    assert!(on.starts_with("HTTP/1.1 200 ") && on.ends_with(&format!(r#"{{"lan":true,"at":["{two}"],"refused":[]}}"#)), "{on}");
    assert!(open(two) && !open(three));
    door.loaded("the model".into(), "built-in");
    assert!(ask(two, &format!("GET /health HTTP/1.1\r\nHost: {at}\r\n\r\n")).starts_with("HTTP/1.1 200 "));
    // The address changes: the old listener is ended at once, and its port is free again.
    let moved = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.3"]}"#);
    assert!(moved.ends_with(&format!(r#"{{"lan":true,"at":["{three}"],"refused":[]}}"#)), "{moved}");
    assert!(!open(two) && open(three));
    let held = TcpListener::bind(two).expect("the ended listener's port is free");
    // An address another program holds the port of is refused, with why, and the others are let in.
    let both = lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2", "127.0.0.3"]}"#);
    assert!(both.contains(&format!(r#""at":["{three}"],"refused":["{two}: "#)), "{both}");
    drop(held);
    // A new key alone keeps the addresses; none at all ends every listener.
    let key = lan(r#"{"key": "a-new-key-of-twenty-chars"}"#);
    assert!(key.ends_with(&format!(r#"{{"lan":true,"at":["{three}"],"refused":[]}}"#)), "{key}");
    let none = lan(r#"{"key": "a-new-key-of-twenty-chars", "at": []}"#);
    assert!(none.ends_with(r#"{"lan":true,"at":[],"refused":[]}"#) && !open(three), "{none}");
    lan(r#"{"key": "abcdefghijklmnop0123", "at": ["127.0.0.2"]}"#);
    let off = lan(r#"{"key": ""}"#);
    assert!(off.starts_with("HTTP/1.1 200 ") && off.ends_with(r#"{"lan":false,"at":[],"refused":[]}"#), "{off}");
    assert!(!open(two) && !open(three));
    assert!(ask(at, &format!("GET /health HTTP/1.1\r\nHost: {at}\r\n\r\n")).starts_with("HTTP/1.1 200 "));
}

/// Which connections of the network's other devices reach the door at all, before the key is asked: on a door that takes
/// every address of this PC (a start with KEYHOLE_LAN_KEY), those to an address the app named (KEYHOLE_LAN_AT, then
/// `POST /keyhole/lan`), and every one where none was named; this PC's own programs always. The addresses named are
/// taken as IP addresses, each once, 0.0.0.0 and :: left out.
#[test]
fn other_devices_reach_only_the_addresses_named() {
    use super::door::{addresses, lets_in};
    use std::net::IpAddr;
    let ip = |a: &str| a.parse::<IpAddr>().unwrap();
    let (home, vpn, here) = (ip("192.168.1.23"), ip("100.101.102.103"), ip("127.0.0.1"));
    let named = addresses(["192.168.1.23", " 192.168.1.23", "not an address", "0.0.0.0", "::", "fd00::1", ""].into_iter());
    assert_eq!(named, [home, ip("fd00::1")]);
    assert!(lets_in(None, ip("192.168.1.50"), vpn) && lets_in(Some(&named), ip("192.168.1.50"), home));
    assert!(!lets_in(Some(&named), ip("100.64.0.9"), vpn) && !lets_in(Some(&[]), ip("192.168.1.50"), home));
    assert!(lets_in(Some(&[]), here, vpn) && lets_in(Some(&named), ip("::1"), vpn));
}

/// A request that comes a byte at a time is refused once its head's or its body's time is up, however often the
/// bytes come: the server waited for each byte up to 60 s before.
#[test]
fn a_request_that_comes_slowly_is_refused_in_time() {
    use super::http::read_request;
    use std::io::Write;
    use std::time::{Duration, Instant};
    let short = Duration::from_millis(400);
    for (fast, slow) in [("POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1", "\r\nX-Slow: 123456789"), ("POST /v1/messages HTTP/1.1\r\nContent-Length: 90\r\n\r\n", "0123456789")] {
        // A byte every 50 ms for 4 s, unless the server closes the connection.
        let (s, client) = connection(move |mut c| {
            c.write_all(fast.as_bytes()).unwrap();
            for &b in slow.as_bytes().iter().cycle().take(80) {
                std::thread::sleep(Duration::from_millis(50));
                if c.write_all(&[b]).is_err() {
                    break;
                }
            }
        });
        let t = Instant::now();
        let read = read_request(&s, [short, short], "", &Default::default());
        assert!(matches!(read, Err((400, _))) && t.elapsed() < 4 * short, "{fast:?}: {read:?} in {:?}", t.elapsed());
        drop(s);
        client.join().unwrap();
    }
}

/// A reply's write to a client that has stopped reading fails once it has waited `WRITE_WAIT` (here a fifth of a
/// second), and the reply ends as one whose client has gone: before, the write waited for good.
#[test]
fn a_client_that_does_not_read_ends_the_reply() {
    use super::http::{event, taken, WRITE_WAIT};
    use std::time::{Duration, Instant};
    let (stop, wait) = std::sync::mpsc::channel::<()>();
    let (s, client) = connection(move |_c| _ = wait.recv()); // connected, and never reading
    taken(&s);
    assert_eq!(s.write_timeout().unwrap(), Some(WRITE_WAIT));
    s.set_write_timeout(Some(Duration::from_millis(200))).unwrap();
    let (piece, t) = ("x".repeat(1 << 16), Instant::now());
    assert!((0..100_000).try_for_each(|_| event(&s, &piece)).is_err() && t.elapsed() < Duration::from_secs(20));
    stop.send(()).unwrap();
    client.join().unwrap();
}

/// A body grows as it comes, never ahead of it: a client that announces 400 MB and sends 1 MiB has the server hold
/// 2 MiB, where room for the whole announced body was made before a byte of it had come. A whole body is read as it was
/// sent, in at most twice its bytes.
#[test]
fn a_body_grows_as_it_comes() {
    use super::http::grow;
    use std::io::Read;
    let (mut came, mut body) = (std::io::repeat(b'x').take(1 << 20), vec![]);
    let e = grow(&mut came, 400_000_000, &mut body).unwrap_err();
    assert!(e.to_string().contains("cut off after 1048576 of its 400000000 bytes"), "{e}");
    assert!(body.len() == 1 << 20 && body.capacity() <= 2 << 20, "{} bytes in room for {}", body.len(), body.capacity());
    for n in [0, 1, 1 << 20, (1 << 20) + 1, 5_000_000] {
        let sent: Vec<u8> = (0..n + 7).map(|i| (i * 31 % 251) as u8).collect();
        let mut body = b"head".to_vec();
        grow(&mut &sent[..], n, &mut body).unwrap();
        assert!(body[4..] == sent[..n] && body.capacity() <= 2 * body.len() + (1 << 20), "{n}: room for {}", body.capacity());
    }
}

/// The server holds `HELD_MOST` bytes of bodies at once, and reads `READ_AT_ONCE` bodies at once: a request past either
/// is refused with 503 once its body has come, and is answered again once the others are done with. Before, every body
/// was held whatever the others held: six connections that announced 500 MB each and sent 1 MB took 2.9 GB of the
/// engine's RAM.
#[test]
fn the_server_holds_bodies_within_bounds() {
    use super::http::{read_request, Bodies, HELD_MOST, READ_AT_ONCE};
    use std::io::Write;
    use std::sync::{mpsc::channel, Arc};
    use std::time::Duration;
    let bodies = Arc::new(Bodies::default());
    let waits = [Duration::from_secs(10), Duration::from_secs(10)];
    // A connection that announces `n` bytes and sends `sent` of them, then waits for a word before it closes; the
    // server's read of it, on a thread of its own: the status or the body.
    let open = |n: usize, sent: usize| {
        let (close, wait) = channel::<()>();
        let head = format!("POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: {n}\r\n\r\n{}", "x".repeat(sent));
        let (s, client) = connection(move |mut c| {
            c.write_all(head.as_bytes()).unwrap();
            _ = wait.recv();
        });
        let bodies = bodies.clone();
        let read = std::thread::spawn(move || read_request(&s, waits, "", &bodies).map(|(_, _, body, hold)| (body, hold)));
        (close, client, read)
    };
    let until = |want: (usize, usize)| {
        let t = std::time::Instant::now();
        while bodies.now() != want && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(bodies.now(), want);
    };
    // Two bodies as large as the server takes, each 1 KiB of it come: all the room there is. A third is refused.
    let large: Vec<_> = (0..2).map(|_| open(HELD_MOST / 2, 1024)).collect();
    until((HELD_MOST, 2));
    let (close, client, read) = open(10, 10);
    let refused = read.join().unwrap().map(|(body, _)| body);
    assert!(matches!(&refused, Err((503, m)) if m.contains("no room")), "{refused:?}");
    (close.send(()).unwrap(), client.join().unwrap());
    // Once they are gone, a request is read whole, and holds its bytes until it is dropped.
    for (close, client, read) in large {
        close.send(()).unwrap();
        assert!(matches!(read.join().unwrap(), Err((400, _))));
        client.join().unwrap();
    }
    until((0, 0));
    let (close, client, read) = open(10, 10);
    let (body, hold) = read.join().unwrap().unwrap();
    assert_eq!((body.as_slice(), bodies.now()), (&b"xxxxxxxxxx"[..], (10, 0)));
    (drop(hold), close.send(()).unwrap(), client.join().unwrap());
    until((0, 0));
    // As many bodies as are read at once, that come slowly: the next is refused, and they keep their places.
    let slow: Vec<_> = (0..READ_AT_ONCE).map(|_| open(10, 1)).collect();
    until((10 * READ_AT_ONCE, READ_AT_ONCE));
    let (close, client, read) = open(10, 10);
    let refused = read.join().unwrap().map(|(body, _)| body);
    assert!(matches!(&refused, Err((503, m)) if m.contains("at once")), "{refused:?}");
    (close.send(()).unwrap(), client.join().unwrap());
    for (close, client, read) in slow {
        close.send(()).unwrap();
        assert!(matches!(read.join().unwrap(), Err((400, _))));
        client.join().unwrap();
    }
    until((0, 0));
}

/// A reply the engine fails in the middle of ends in its API's words: a stream with an error event and its end (each
/// chunk whole, then the chunk of 0), a reply that does not stream with a 500. Before, a stream stopped where it was, and
/// a request that did not stream had no answer at all.
#[test]
fn a_reply_that_fails_ends_in_its_apis_words() {
    use super::{failure, Api};
    use std::io::Read;
    // A chunked body's chunks, and whether it ended with the chunk of 0.
    fn chunks(mut t: &str) -> (Vec<String>, bool) {
        let mut out = vec![];
        while let Some((size, rest)) = t.split_once("\r\n") {
            let n = usize::from_str_radix(size, 16).expect("a chunk's size");
            if n == 0 {
                return (out, rest == "\r\n");
            }
            assert_eq!(&rest[n..n + 2], "\r\n");
            out.push(rest[..n].to_string());
            t = &rest[n + 2..];
        }
        (out, false)
    }
    let said = |api: Api, stream: bool| {
        let (send, got) = std::sync::mpsc::channel();
        let (s, client) = connection(move |mut c| {
            let mut all = String::new();
            c.read_to_string(&mut all).unwrap();
            send.send(all).unwrap();
        });
        failure(&s, api, stream, "the drive could not be read").unwrap();
        drop(s);
        client.join().unwrap();
        got.recv().unwrap()
    };
    let (events, ended) = chunks(&said(Api::Chat, true));
    assert!(ended, "{events:?}");
    assert_eq!(events, [r#"data: {"error":{"message":"the drive could not be read","type":"server_error","param":null,"code":null}}"#.to_string() + "\n\n", "data: [DONE]\n\n".into()]);
    let (events, ended) = chunks(&said(Api::Messages, true));
    assert!(ended, "{events:?}");
    assert_eq!(events, ["event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"the drive could not be read\"}}\n\n"]);
    let whole = said(Api::Chat, false);
    assert!(whole.starts_with("HTTP/1.1 500 Internal Server Error\r\n") && whole.ends_with(r#"{"error":{"message":"the drive could not be read","type":"server_error","param":null,"code":null}}"#), "{whole}");
    let whole = said(Api::Messages, false);
    assert!(whole.starts_with("HTTP/1.1 500 Internal Server Error\r\n") && whole.ends_with(r#"{"type":"error","error":{"type":"api_error","message":"the drive could not be read"}}"#), "{whole}");
}

/// A call's id holds a number drawn at the engine's start: the ids of the first request's calls are not those of the
/// first request after another start. They began again at `toolu_1_0` with every start before, and a conversation that
/// went on after one held two calls of one id.
#[test]
fn call_ids_differ_from_one_start_to_the_next() {
    use super::{call_id, drawn, Api};
    assert_eq!(call_id(Api::Chat, 0xc0ffee, 3, 1), "call_00c0ffee_3_1");
    assert_eq!(call_id(Api::Messages, 0xc0ffee, 3, 1), "toolu_00c0ffee_3_1");
    let starts: Vec<u32> = (0..64).map(|_| drawn()).collect();
    let ids: std::collections::BTreeSet<String> = starts.iter().map(|&start| call_id(Api::Messages, start, 1, 0)).collect();
    assert_eq!(ids.len(), 64, "{starts:x?}");
}
