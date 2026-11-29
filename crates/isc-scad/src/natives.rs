//! OpenSCAD's builtin functions (builtins.rs) and geometry modules (modules.rs), as the
//! evaluator asks for them, and after OpenSCAD's modules ImpliSCAD's own (extensions.rs).

use crate::eval::Natives;
use crate::params::Args;
use crate::value::Value;
use isc_csg::Call;
use std::path::Path;
use std::rc::Rc;

/// OpenSCAD's builtins. `cwd` is the directory OpenSCAD would run in: file names import and
/// surface print are made relative to it (None: this process's current directory).
#[derive(Default)]
pub struct OpenScad {
    pub cwd: Option<std::path::PathBuf>,
}

struct Host<'a> {
    warnings: &'a mut Vec<String>,
    modules: &'a [Rc<str>],
    specials: &'a dyn Fn(&str) -> Option<Value>,
    file: &'a Path,
    cwd: Option<&'a Path>,
}

impl crate::builtins::Host for Host<'_> {
    fn warn(&mut self, message: String) {
        self.warnings.push(message);
    }

    fn parent_module(&self, n: usize) -> Option<String> {
        let s = self.modules.len();
        (n < s).then(|| self.modules[s - 1 - n].to_string())
    }

    fn special(&self, name: &str) -> Option<Value> {
        (self.specials)(name)
    }

    fn file(&self) -> Option<&Path> {
        (!self.file.as_os_str().is_empty()).then_some(self.file)
    }

    fn cwd(&self) -> Option<&Path> {
        self.cwd
    }
}

impl Natives for OpenScad {
    fn is_function(&self, name: &str) -> bool {
        crate::builtins::is_builtin(name)
    }

    fn call_function(&self, name: &str, args: Args, specials: &dyn Fn(&str) -> Option<Value>, warnings: &mut Vec<String>, modules: &[Rc<str>], file: &Path) -> Value {
        let mut host = Host { warnings, modules, specials, file, cwd: self.cwd.as_deref() };
        crate::builtins::call(name, args, &mut host).unwrap_or(Value::Undef)
    }

    fn module_children(&self, name: &str) -> Option<bool> {
        crate::modules::takes_children(name).or_else(|| crate::extensions::takes_children(name))
    }

    fn instantiate(&self, name: &str, args: Args, specials: &dyn Fn(&str) -> Option<Value>, children: Vec<Call>, has_children: bool, line: usize, file: &Path, warnings: &mut Vec<String>) -> Option<Call> {
        if crate::modules::takes_children(name).is_none() {
            // Not one of OpenSCAD's: ImpliSCAD's own, if it is one of those.
            return crate::extensions::instantiate(name, args, specials, has_children, line, warnings).flatten();
        }
        let opts = crate::modules::Options { file: Some(file.to_path_buf()), cwd: self.cwd.clone(), ..Default::default() };
        crate::modules::instantiate_with(name, args, specials, children, has_children, line, &opts, warnings).flatten()
    }
}
